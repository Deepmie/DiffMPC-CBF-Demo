from pathlib import Path
import hashlib,shutil
root=Path('../../../examples/metadrive-parallel/experiments/ct-br-mle')
for name in ['trainer.py','main.py']:
    shutil.copyfile(root/name,'live/'+name)
manifest=[]
for line in Path('eval_snapshot.sha256').read_text().splitlines():
    digest,f=line.split('  ')
    if f in (str(root/'trainer.py'), str(root/'main.py')):
        digest=hashlib.sha256(Path(f).read_bytes()).hexdigest()
    manifest.append(digest+'  '+f)
Path('inputs.sha256').write_text('\n'.join(manifest)+'\n')
