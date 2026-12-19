from pathlib import Path
p=Path('metadrive_parallel/experiments/ct_br_spe/trainer.py')
s=p.read_text().replace('        for epoch in range(1):',"""        import os
        seq=os.environ.get('SEQ','epoch_99,safe_arrive').split(',')
        for epoch,name in enumerate(seq):
            cp=torch.load(name+'.pt',weights_only=True)
            self._mpc.load_state_dict(cp['state_dict'])""").replace("record('base',","record(os.getenv('TAG','warm')+str(epoch),").replace('            gradients(self._mpc, optimizer,','            if epoch<len(seq)-1:continue\n            gradients(self._mpc, optimizer,')
p.write_text(s)
