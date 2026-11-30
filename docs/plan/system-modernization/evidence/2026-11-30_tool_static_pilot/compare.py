"""Run three isolated analyzers on identical authored sources; retain raw outputs."""
from pathlib import Path
import hashlib,json,os,subprocess,tempfile,shutil,time
E=Path(__file__).resolve().parent
R=Path.cwd()
ROOT=R/"data_module/data/s4-tool-static-v1"
BASE=R/"data_module/data/s4-agents-environment-v1/optional-scheduler-candidate/.venv/bin"
SOLC=Path.home()/".solc-select/artifacts/solc-0.8.22/solc-0.8.22"
TOOLS={"slither-0.11.5":BASE/"slither","slither-0.11.6":ROOT/"slither/.venv/bin/slither","wake-4.22.1":ROOT/"wake/.venv/bin/wake"}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(cmd,cwd,env,seconds=25):
 start=time.monotonic()
 try:
  r=subprocess.run(["unshare","-Urn","--",*map(str,cmd)],cwd=cwd,env=env,capture_output=True,text=True,timeout=seconds)
  return {"exit_code":r.returncode,"stdout":r.stdout,"stderr":r.stderr,"seconds":round(time.monotonic()-start,3)}
 except subprocess.TimeoutExpired as x:
  return {"exit_code":None,"status":"TIMEOUT","stdout":(x.stdout or b"").decode(errors="replace"),"stderr":(x.stderr or b"").decode(errors="replace"),"seconds":round(time.monotonic()-start,3)}
def main():
 rows=[]; rosters={}
 cases=json.loads((E/"cases.json").read_text())["cases"]
 for tool,exe in TOOLS.items():
  wake=tool.startswith("wake")
  for case in cases+[dict(cases[1],id="unsupported-detector-01")]:
   with tempfile.TemporaryDirectory(prefix="sentinel-static-compare-") as t:
    tmp=Path(t);project=tmp/"project";project.mkdir();home=tmp/"home";home.mkdir()
    xdg=tmp/"xdg";shutil.copytree(ROOT/"compiler-cache",xdg)
    env={"HOME":str(home),"XDG_DATA_HOME":str(xdg),"PATH":str(exe.parent)+":/usr/bin:/bin","LANG":"C.UTF-8","TMPDIR":t,"PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1","NO_COLOR":"1","COLUMNS":"160"}
    for f,source in case["files"].items():
     p=project/f;p.write_text(source);assert sha(p)==case["files_sha256"][f]
    if tool not in rosters:
     cmd=[exe,"detect","list"] if wake else [exe,"--list-detectors"]
     rosters[tool]=run(cmd,project,env)
    coverage=None
    unsupported=case["id"]=="unsupported-detector-01"
    if wake:
     # Compile export enumerates actual compiled sources, not merely discovered files.
     compile_run=run([exe,"compile","--target-version","0.8.22","--no-artifacts","--force","--export","json"],project,env)
     compiled=project/".wake/sources.json"; observed={}
     if compiled.is_file():
      build=json.loads(compiled.read_text())
      for path,value in build.get("sources",{}).items():
       relative=str(Path(path).relative_to(project))
       observed[relative]=hashlib.sha256(value["content"].encode()).hexdigest()
     coverage={"compile_run":compile_run,"compiled_source_sha256":observed,"exact_source_population":observed==case["files_sha256"],"requested_detector_available":not unsupported}
     # Preserve native detect behavior for all controls; never credit it alone.
     cmd=[exe,"detect","--target-version","0.8.22","--no-artifacts","--export","json"]
     if unsupported:cmd+=["--only","sentinel-nonexistent-detector"]
     cmd+=["all"];report=project/".wake/detections.json"
    else:
     cmd=[exe,"Main.sol","--solc",SOLC,"--fail-none","--json","results.json"]
     if case["id"]=="unsupported-detector-01":cmd+=["--detect","sentinel-nonexistent-detector"]
     report=project/"results.json"
    row=run(cmd,project,env)
    raw=None
    if report.is_file():
     try:raw=json.loads(report.read_text())
     except ValueError:row["parse_error"]=True
    findings=[]
    if wake and isinstance(raw,list):
     for f in raw:
      loc=f["detection"]["location"]
      findings.append({"detector":f["detector_name"],"path":loc.get("relative_path"),"start_line":loc.get("start_line"),"end_line":loc.get("end_line"),"suppressed":f.get("suppressed"),"impact":f.get("impact")})
    elif isinstance(raw,dict):
     for f in (raw.get("results") or {}).get("detectors",[]):
      findings.append({"detector":f["check"],"impact":f["impact"],"elements":[{"path":x.get("source_mapping",{}).get("filename_relative"),"lines":x.get("source_mapping",{}).get("lines")} for x in f.get("elements",[])]})
    if wake:
     native=row["exit_code"] in (0,3) and isinstance(raw,list)
     completed=native and coverage["compile_run"]["exit_code"]==0 and coverage["exact_source_population"] and coverage["requested_detector_available"]
     # Refuse known diagnostics even when native exit is zero.
     if "Unable to compile following files" in row["stdout"]+row["stderr"] or "Detector sentinel-nonexistent-detector not found" in row["stdout"]+row["stderr"]:completed=False
    else:
     native=row["exit_code"]==0 and isinstance(raw,dict) and raw.get("success") is True
     completed=native and not unsupported
    row.update({"tool":tool,"case":case["id"],"completed":completed,"native_success":native,"coverage":coverage,"raw_report":raw,"findings":findings,"files_sha256":case["files_sha256"],"requested_detector":"sentinel-nonexistent-detector" if unsupported else "all"})
    row=json.loads(json.dumps(row).replace(t,"<scratch>"));rows.append(row)
    print(tool,case["id"],row["exit_code"],completed,[(x["detector"],x.get("suppressed")) for x in findings],flush=True)
 with (E/"comparison.json").open("x") as f:json.dump({"compiler_sha256":sha(SOLC),"case_sha256":sha(E/"cases.json"),"network_isolated":True,"tools":{n:{"launcher_sha256":sha(p)} for n,p in TOOLS.items()},"rosters":rosters,"rows":rows},f,indent=2);f.write("\n")
if __name__=="__main__":main()
