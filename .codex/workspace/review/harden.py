from pathlib import Path
p=Path('recommended/diffmpc_cbf_cp/diffmpc_cbf_parallel.py')
s=p.read_text().replace('        for qc in self._qp_config:', '''        # Route non-positive-definite rows through the existing regularization retry.
        _, info = torch.linalg.cholesky_ex(_Qv)
        pending &= info == 0
        for qc in self._qp_config:''').replace('            Q, p, G, q, A, b, Gs, qs, As, bs =','            if ids.numel() == 0:\n                break\n            Q, p, G, q, A, b, Gs, qs, As, bs =').replace('solve_qp(Q, p, _Gs[ids], _qs[ids], _As[ids], _bs[ids], eps, maxIter)','solve_qp(Q, p, Gs, qs, As, bs, eps, maxIter)')
p.write_text(s)
p=Path('recommended/metadrive_parallel/trainer.py')
s=p.read_text().replace('        for epoch in range(self._num_epoch):','        last_losses = (0., 0., 0.)\n        for epoch in range(self._num_epoch):').replace('                    loss_policy_partial.backward()','''                    if loss_policy_partial.requires_grad and valid.any():
                        loss_policy_partial.backward()''').replace('                    lstot = lsply + lsdym','                    last_losses = (lsply + lsdym, lsply, lsdym)').replace('        return lstot, lsply, lsdym','        return last_losses').replace('import os\nimport shutil\n','').replace('        if os.path.exists(tensorboard_log_path):\n            shutil.rmtree(tensorboard_log_path)\n','')
p.write_text(s)
