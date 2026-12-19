from pathlib import Path
p=Path('metadrive_parallel/experiments/ct_br/panel.py')
s=p.read_text().replace('    bsz: int = 5','    seeds=list(map(int,os.getenv("SEEDS","201,202,203,204,205").split(",")))\n    bsz=len(seeds)').replace('    seeds=list(range(201,206))','').replace('get_config(5, 201','get_config(max(seeds)-min(seeds)+1, min(seeds)').replace('vref: float = 10.0','vref = float(os.getenv("SPEED",10.))').replace('        es,en,epsi=', '''        psi1=h[:,1,:3]-(1-mpc.g[:,0,:3,0])*h[:,0,:3]
        es,en,epsi=''').replace('row=dict(t=k+1,','row=dict(t=k+1,psi1=psi1[i].min().item(),road=h[i,:,3:].min().item(),').replace('                env.reset_async([seeds[i]],[i]);env.recv_step()','                env.reset_async([seeds[i]],[i]);env.recv_step();mpc.reset([int(i)])')
p.write_text(s)
