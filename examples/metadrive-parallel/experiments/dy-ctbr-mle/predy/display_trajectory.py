from diffmpc_cbf import DmcfAdad
from numpy import ndarray
from torch import Tensor
import torch
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import List, Dict, Tuple
import os

TRAJ_COLORS = {
    'true': '#222222',
    'pred-0': '#1f77b4',
    'pred-49': '#ff7f0e',
    'pred-99': '#2ca02c',
    'pred-149': '#d62728',
    'pred-199': '#9467bd',
}

class Display:
    def __init__(
            self,
            mpc: DmcfAdad,
            nx: int,
            nu: int,
            T: int,
            batch_size: int,
            root_path: str
        ):
        self._mpc = mpc
        self._nx = nx
        self._nu = nu
        self._T = T
        self._bsz = batch_size
        self._root_path = root_path

    def _mask_idm(self, env_ids: ndarray, labels: ndarray, i: int) -> ndarray:
        return (env_ids == i) & (labels == 'IDMPolicy')

    def _true_traj(self, ys: Tensor, env_ids: ndarray, labels: ndarray, i: int) -> ndarray:
        return ys.detach().cpu().numpy()[self._mask_idm(env_ids, labels, i)]

    def _true_segment(self, xs: Tensor, ys: Tensor, env_ids: ndarray, labels: ndarray, i: int, s: int) -> ndarray:
        mask = self._mask_idm(env_ids, labels, i)
        _xs = xs.detach().cpu().numpy()[mask]
        _ys = ys.detach().cpu().numpy()[mask]
        start = _xs[s, :self._nx]
        future = _ys[s: s + self._T]
        return np.concatenate([start[None, :], future], axis=0)  # (T+1, nx)

    def _open_loop_segment(self, _xs: Tensor, s: int) -> ndarray:
        _x = _xs[s, :self._nx].detach()
        _us = _xs[s: s + self._T, self._nx:]
        traj = [_x.detach().cpu().numpy()]
        with torch.no_grad():
            for t in range(self._T):
                _tau = torch.concat([_x, _us[t]], dim=-1).unsqueeze(0)
                params = ({'hid': self._mpc._dynamic._get_hidden(_tau, None)}, {'hid': 0})
                y_pred = self._mpc._dynamic.forward(_tau.unsqueeze(1), params)[0, 0, :]
                _x = y_pred
                traj.append(_x.detach().cpu().numpy())
        return np.stack(traj, axis=0)  # (T+1, nx)

    def _collect_open_loop(self, xs: Tensor, env_ids: ndarray, labels: ndarray, split_num: int = 5) -> Dict[int, List[Tuple[int, ndarray]]]:
        bank: Dict[int, List[Tuple[int, ndarray]]] = {}
        for i in range(self._bsz):
            _xs = xs[self._mask_idm(env_ids, labels, i)]
            N = _xs.shape[0]
            bank[i] = []
            if N <= self._T:
                continue
            step = max(N // split_num, 1)
            starts = [k * step for k in range(split_num) if k * step + self._T <= N]
            for s in starts: bank[i].append((s, self._open_loop_segment(_xs, s)))
        return bank

    def _wrap_angle(self, err: ndarray) -> ndarray:
        return np.arctan2(np.sin(err), np.cos(err))

    def _save_plotly_traj(self, xs: Tensor, ys: Tensor, env_ids: ndarray, labels: ndarray, pred_bank: Dict[str, Dict[int, List[Tuple[int, ndarray]]]]):
        fig = make_subplots(rows=2, cols=2, subplot_titles=('open-loop xy', 'xy error', 'heading error', 'speed / vy / yaw-rate error'), horizontal_spacing=0.08, vertical_spacing=0.12)

        prefixes = list(pred_bank.keys())
        n_env = self._bsz
        traces_per_env = []

        for i in range(n_env):
            visible = (i == 0)
            n_before = len(fig.data)

            true_xy = self._true_traj(ys, env_ids, labels, i)
            fig.add_trace(go.Scatter(
                x=true_xy[:, 0], y=true_xy[:, 1],
                mode='lines+markers',
                name='true',
                legendgroup='true',
                showlegend=True,
                visible=visible,
                line=dict(color=TRAJ_COLORS['true'], width=2),
                marker=dict(size=5),
                hovertemplate='true<br>px=%{x:.3f}<br>py=%{y:.3f}<extra></extra>',
            ), row=1, col=1)

            for prefix in prefixes:
                color = TRAJ_COLORS[prefix]
                first = True
                for s, pred in pred_bank[prefix].get(i, []):
                    true_seg = self._true_segment(xs, ys, env_ids, labels, i, s)
                    horizon = np.arange(pred.shape[0])
                    xy_err = np.linalg.norm(pred[:, 0:2] - true_seg[:, 0:2], axis=-1)
                    psi_err = np.abs(self._wrap_angle(pred[:, 2] - true_seg[:, 2]))
                    v_err = np.abs(pred[:, 3] - true_seg[:, 3])
                    vy_err = np.abs(pred[:, 4] - true_seg[:, 4])
                    r_err = np.abs(pred[:, 5] - true_seg[:, 5])

                    fig.add_trace(go.Scatter(
                        x=pred[:, 0], y=pred[:, 1],
                        mode='lines+markers',
                        name=prefix,
                        legendgroup=prefix,
                        showlegend=first,
                        visible=visible,
                        line=dict(color=color, width=2),
                        marker=dict(size=5),
                        hovertemplate=(f'{prefix}<br>start={s}<br>'
                                        'px=%{x:.3f}<br>py=%{y:.3f}<extra></extra>'),
                    ), row=1, col=1)

                    fig.add_trace(go.Scatter(
                        x=horizon, y=xy_err,
                        mode='lines+markers',
                        name=prefix,
                        legendgroup=prefix,
                        showlegend=False,
                        visible=visible,
                        line=dict(color=color, width=2),
                        marker=dict(size=5),
                        hovertemplate=(
                            f'{prefix}<br>start={s}<br>'
                            'step=%{x}<br>xy_err=%{y:.4f} m<extra></extra>'),
                    ), row=1, col=2)
                    
                    fig.add_trace(go.Scatter(
                        x=horizon, y=psi_err,
                        mode='lines+markers',
                        name=prefix,
                        legendgroup=prefix,
                        showlegend=False,
                        visible=visible,
                        line=dict(color=color, width=2),
                        marker=dict(size=5),
                        hovertemplate=(
                            f'{prefix}<br>start={s}<br>'
                            'step=%{x}<br>|psi_err|=%{y:.4f} rad<extra></extra>'),
                    ), row=2, col=1)
                    
                    fig.add_trace(go.Scatter(
                        x=horizon, y=v_err,
                        mode='lines',
                        name=f'{prefix}-v',
                        legendgroup=prefix,
                        showlegend=False,
                        visible=visible,
                        line=dict(color=color, width=2),
                        hovertemplate=(
                            f'{prefix}<br>start={s}<br>'
                            'step=%{x}<br>|v_err|=%{y:.4f}<extra></extra>'),
                    ), row=2, col=2)

                    fig.add_trace(go.Scatter(
                        x=horizon, y=vy_err,
                        mode='lines',
                        name=f'{prefix}-vy',
                        legendgroup=prefix,
                        showlegend=False,
                        visible=visible,
                        line=dict(color=color, width=2, dash='dash'),
                        hovertemplate=(
                            f'{prefix}<br>start={s}<br>'
                            'step=%{x}<br>|vy_err|=%{y:.4f}<extra></extra>'),
                    ), row=2, col=2)

                    fig.add_trace(go.Scatter(
                        x=horizon, y=r_err,
                        mode='lines',
                        name=f'{prefix}-r',
                        legendgroup=prefix,
                        showlegend=False,
                        visible=visible,
                        line=dict(color=color, width=2, dash='dot'),
                        hovertemplate=(
                            f'{prefix}<br>start={s}<br>'
                            'step=%{x}<br>|r_err|=%{y:.4f}<extra></extra>'),
                    ), row=2, col=2)
                    
                    first = False
            traces_per_env.append(len(fig.data) - n_before)

        buttons = []
        total = len(fig.data)
        offset = 0
        for i, n_tr in enumerate(traces_per_env):
            vis = [False] * total
            for k in range(n_tr):
                vis[offset + k] = True
            buttons.append(dict(
                label=f'env{i}',
                method='update',
                args=[{'visible': vis}, {'title': f'env{i} open-loop prediction'}],
            ))
            offset += n_tr

        fig.update_layout(
            title='env0 open-loop prediction',
            height=900,
            width=1200,
            legend=dict(groupclick='togglegroup'),
            updatemenus=[dict(
                buttons=buttons,
                direction='down',
                x=0.0, y=1.15,
                xanchor='left', yanchor='top',
            )],
            hovermode='closest',
        )
        fig.update_xaxes(title_text='px', row=1, col=1)
        fig.update_yaxes(title_text='py', scaleanchor='x', scaleratio=1, row=1, col=1)
        fig.update_xaxes(title_text='horizon step', row=1, col=2)
        fig.update_yaxes(title_text='xy error [m]', row=1, col=2)
        fig.update_xaxes(title_text='horizon step', row=2, col=1)
        fig.update_yaxes(title_text='|psi error| [rad]', row=2, col=1)
        fig.update_xaxes(title_text='horizon step', row=2, col=2)
        fig.update_yaxes(title_text='abs error', row=2, col=2)

        out_path = os.path.join(self._root_path, 'traj-change.html')
        fig.write_html(out_path, include_plotlyjs='cdn')
        print(f'wrote {out_path}')