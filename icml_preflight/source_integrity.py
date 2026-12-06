from .core import *

def run(source,out):
    code_root=Path(__file__).resolve().parent.parent;snapshot=code_root/'luna_pairwise_cross_encoder/infra_snapshot';ref=read(snapshot/'VERIFIED_REF.json');infra={}
    for relative,expected in ref['files'].items():
        p=snapshot/relative
        if not p.is_file() or sha(p)!=expected:raise ValueError('Pinned infrastructure snapshot drift '+relative)
        infra[relative]=expected
    files=['utility_engineering_replication/engine.py','utility_engineering_replication/transport.py','utility_nonlinear_choice/engine.py','utility_nonlinear_choice/original.py','utility_nonlinear_choice/common.py','utility_luna_transfer/generation.py','utility_factorial_ood/represent.py','utility_factorial_ood/predict.py']
    checked={};archive=out/'historical_source_snapshot';archive.mkdir()
    for relative in files:
        a=source/relative;b=code_root/relative
        if not a.is_file():raise ValueError('Missing audited historical module '+relative)
        checked[relative]=dict(source_sha256=sha(a),present_in_research_baseline=b.is_file(),baseline_sha256=sha(b) if b.is_file() else None,git_tracked_in_data_checkout=bool(subprocess.check_output(['git','-C',str(source),'ls-files','--',relative],text=True).strip()))
        target=archive/relative;target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('x') as f:f.write(a.read_text())
    write(out/'SOURCE_CODE_AND_INFRA_AUDIT.json',dict(status='PASS_HASHED_SNAPSHOT_WITH_VERSION_CONTROL_GAP',version_control_gap='Several legacy analysis modules exist only as untracked files in data checkout and are absent from latest published research baseline. Named audited modules are archived here read-only; full historical source closure is not asserted.',research_baseline='f81737358cb173eed7fe4a9c3afe671fd1cd2d01',data_checkout_commit=commit(source),code=checked,infra_commit=ref['commit'],infra_files=infra,remote_freshness='UNVERIFIED_NO_FETCH_OR_NETWORK',data_directory_explicit=str(source)))
