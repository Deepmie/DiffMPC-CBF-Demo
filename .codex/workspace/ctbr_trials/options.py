from pathlib import Path
p=Path('diffmpc_cbf_cp/diffmpc_cbf_parallel.py')
s=p.read_text().replace('from copy import deepcopy','from copy import deepcopy\nimport os').replace('        self._Tm = self._T+1-self._m','''        self.first_row=bool(int(os.getenv("FIRST","0")))
        self.vehicle_penalty=float(os.getenv("PENALTY","0"))
        if self.first_row and m!=2: raise ValueError("Only second order experiments")
        self._Tm = self._T+1-self._m + int(self.first_row)''')
s=s.replace('        return params\n\n    def _forward', '''        if self.first_row:
            # Last (formerly padded) row holds psi1(0) + its own slack >= 0.
            lower = F.pad(torch.stack([gamma[:,0,:,0]-1,torch.ones_like(gamma[:,0,:,0])],-1),(0,self._T-1))
            self._brwt=torch.cat((self._brwt,lower.unsqueeze(2)),dim=2)
        return params

    def _forward''').replace('        # equation & inequation','''        if self.vehicle_penalty:
            metric += self.vehicle_penalty * slack[..., :3].sum((1,2))
        # equation & inequation''').replace('        # equation jacobian','''        if self.vehicle_penalty:
            _p[:, :self._Tm, self._ntau:self._ntau+3] += self.vehicle_penalty
        # equation jacobian''')
p.write_text(s)
p=Path('metadrive_parallel/system.py')
s=p.read_text().replace('import torch\n','import torch\nimport os\n',1).replace('        self._nh = self._nb - 2','        self.box=bool(int(os.getenv("BOX","0")))\n        self._nh = self._nb - 2')
s=s.replace('        if maskvc is not None: hvc', '''        if self.box:
            # Conservative normalized fourth-power superellipse with near-quadratic growth.
            hvc=(((x_delta/a)**4+(y_delta/b)**4+1e-6)/(2+1e-6)).sqrt()-1
        if maskvc is not None: hvc''')
p.write_text(s)
