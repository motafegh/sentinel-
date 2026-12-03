"""Delivery-only regressions on the allowlisted public fabricated/retained kit."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("sentinel_delivery_kit",ROOT/"tools/reviewer_delivery/kit.py")
kit=importlib.util.module_from_spec(spec);spec.loader.exec_module(kit)
E=ROOT/kit.DELIVERY

class DeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=(E/"manifest.json").read_bytes()
        cls.digest=kit.sha(cls.raw)
        cls.files=kit.source_files(ROOT)
        kit.check_bytes(cls.files,cls.raw,cls.digest)

    def rejected(self,reason,fn):
        with self.assertRaises(kit.Refusal) as ex:fn()
        self.assertEqual(ex.exception.reason,reason)

    def test_inventory_and_first_read_links(self):
        m=kit.check_bytes(self.files,self.raw,self.digest)
        self.assertEqual(len(m["files"]),72)
        self.assertEqual(len(kit.HISTORICAL),31)
        import re
        guide=self.files["START_HERE.md"].decode()
        links=re.findall(r"\]\(([^)]+)\)",guide)
        self.assertEqual(len(links),6)
        for link in links:self.assertIn(link,self.files)
        self.assertNotIn("tools/claim_research/evaluate.py",m["files"])
        self.assertTrue(all(not n.endswith((".pt",".onnx",".env",".pem",".parquet")) for n in self.files))

    def test_missing_each_required_file(self):
        for name in kit.EXPECTED:
            with self.subTest(path=name):
                f=dict(self.files);f.pop(name)
                self.rejected("KIT_POPULATION_MISMATCH",lambda:kit.check_bytes(f,self.raw,self.digest))

    def test_mismatch_each_required_file(self):
        for name in kit.EXPECTED:
            with self.subTest(path=name):
                f=dict(self.files);f[name]+=b" "
                self.rejected("CONTENT_DIGEST_MISMATCH",lambda:kit.check_bytes(f,self.raw,self.digest))

    def test_changed_manifest_cannot_reseal(self):
        m=json.loads(self.raw);name="START_HERE.md";f=dict(self.files);f[name]+=b" "
        m["files"][name].update(kit.fingerprint(f[name]))
        self.rejected("MANIFEST_DIGEST_MISMATCH",lambda:kit.check_bytes(f,kit.encode(m),self.digest))

    def test_schema_refuses_missing_or_unsafe_paths(self):
        for name in ("START_HERE.md","kit.py"):
            m=json.loads(self.raw);m["files"].pop(name);raw=kit.encode(m)
            self.rejected("MANIFEST_POPULATION_MISMATCH",lambda:kit.validate_manifest(raw,kit.sha(raw)))
        m=json.loads(self.raw);m["files"]["../unlisted"]=m["files"].pop("kit.py");raw=kit.encode(m)
        self.rejected("MANIFEST_POPULATION_MISMATCH",lambda:kit.validate_manifest(raw,kit.sha(raw)))
        raw=b'{"schema":"one","schema":"two"}'
        self.rejected("MALFORMED_MANIFEST",lambda:kit.validate_manifest(raw,kit.sha(raw)))

    def test_portable_replay_and_refusal_before_execution(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/"portable";root.mkdir()
            kit.write_files(root,{**self.files,"manifest.json":self.raw})
            self.assertFalse((root/".git").exists())
            cmd=[sys.executable,"-I","-B","-S",str(root/"kit.py"),"replay","--root",str(root),"--manifest-sha256",self.digest]
            p=subprocess.run(cmd,cwd=root,capture_output=True,timeout=60)
            self.assertEqual(p.returncode,0,p.stderr+p.stdout)
            self.assertEqual(p.stdout,(E/"replay.json").read_bytes())
            target=root/"core/tools/reviewer_label_controls.json";target.unlink()
            p=subprocess.run(cmd,cwd=root,capture_output=True,timeout=60)
            self.assertEqual(p.returncode,2)
            result=json.loads(p.stdout)
            self.assertEqual(result["disposition"],"WITHHELD")
            self.assertEqual(result["reason"],"KIT_POPULATION_MISMATCH")
            self.assertNotIn("steps",result)
            self.assertIn("reviewer_label_controls.json",result["detail"])

    def test_extra_and_symlink_refused(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);kit.write_files(root,{**self.files,"manifest.json":self.raw})
            (root/"unexpected.txt").write_text("fabricated\n")
            self.rejected("KIT_POPULATION_MISMATCH",lambda:kit.verify(root,self.digest))
            (root/"unexpected.txt").unlink()
            (root/"unexpected").mkdir()
            self.rejected("KIT_DIRECTORY_MISMATCH",lambda:kit.verify(root,self.digest))
            (root/"unexpected").rmdir()
            target=root/"START_HERE.md";target.unlink();target.symlink_to(root/"kit.py")
            self.rejected("UNSAFE_PATH",lambda:kit.verify(root,self.digest))

    def test_archive_rebuilt_and_readable(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/"portable";root.mkdir();kit.write_files(root,{**self.files,"manifest.json":self.raw})
            a=Path(t)/"a.zip";b=Path(t)/"b.zip"
            self.assertEqual(kit.pack(root,a,self.digest),kit.pack(root,b,self.digest))
            self.assertEqual(a.read_bytes(),b.read_bytes())
            self.assertEqual(a.read_bytes(),(E/"reviewer-kit-v1.zip").read_bytes())
            with zipfile.ZipFile(a) as z:
                self.assertEqual(set(z.namelist()),set(self.files)|{"manifest.json"})
                self.assertIsNone(z.testzip())
            (root/"START_HERE.md").unlink()
            dest=Path(t)/"missing.zip"
            self.rejected("KIT_POPULATION_MISMATCH",lambda:kit.pack(root,dest,self.digest))
            self.assertFalse(dest.exists())

    def test_no_git_reference_no_output(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);out=root/"kit"
            kit.write_files(root,{path:self.files[name] for name,path in kit.LOCAL.items()})
            self.rejected("GIT_REFERENCE_UNAVAILABLE",lambda:kit.build(root,out,self.raw,self.digest))
            self.assertFalse(out.exists())

    def test_missing_delivery_wrapper_no_output(self):
        # The fixed history is available, but a required local wrapper is not.
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);out=root/"kit"
            with patch.object(kit,"git_blob",return_value=b"not used"):
                self.rejected("MISSING_REQUIRED_CONTENT",lambda:kit.build(root,out,self.raw,self.digest))
            self.assertFalse(out.exists())

    def test_replay_mismatch_not_a_pass(self):
        # Mock only the subprocess-return boundary, not the actual replay proof.
        proc=subprocess.CompletedProcess([],0,b"not the recorded output",b"")
        with patch.object(kit.subprocess,"run",return_value=proc):
            self.rejected("REPLAY_OUTPUT_MISMATCH",lambda:kit.replay(self.files))

    def test_existing_destination_untouched(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);dest=root/"existing";dest.mkdir();canary=dest/"canary.txt";canary.write_text("unchanged")
            self.rejected("DESTINATION_EXISTS",lambda:kit.build(ROOT,dest,self.raw,self.digest))
            self.assertEqual(canary.read_text(),"unchanged")

if __name__=="__main__":unittest.main()
