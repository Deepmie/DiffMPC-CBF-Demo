这次只改名义道路几何：路段接头合并、参考截面跟着车身采样点走、用矩形边界点代替单截面投影。`road_margin` 仍保持常数，不加随状态变化的残差。

核心变化是：每个预测姿态取车身 4 个角点和 4 个边中点，把这些点投影到加密后的车道中心线上，再用该点自己的局部截面计算左右间隙。直道上这与原来的车身投影等价；弯道上不再强迫整车共用 `pref[t]` 那一条法向截面。

### 1. `examples/metadrive-parallel/experiments/ct-br-mle/env/transitor.py`

在类里增加路线采样长度，并替换路面、净空和规划相关函数：

```python
class EnvTransitor:
    def __init__(
            self,
            env: MetaDriveEnv,
            T: int,
            delta_t: float,
            vref: float,
            nobs: float,
            aref: float = 2.5,
            nrd: int = 80,
            ds: float = 0.5,
        ):
        self._env = env
        self._T = T
        self._delta_t = delta_t
        self._vref = vref
        self._aref = aref
        self._nobs = nobs
        self._nrd = nrd
        self._ds = ds
        self._pad = 6.0

    def _segment_polygons(self, lane: PGLane) -> List[BaseGeometry]:
        start, end = lane.index[0], lane.index[1]
        parallel = self._env.engine.current_map.road_network.graph[start][end]
        return [item.shapely_polygon for item in parallel]

    def _previous_polygons(self, lane: PGLane) -> List[BaseGeometry]:
        nodes = self._ego.navigation.checkpoints
        for i in range(1, len(nodes)):
            if nodes[i] == lane.index[0] and nodes[i - 1] != lane.index[0]:
                prev = self._env.engine.current_map.road_network.graph[nodes[i - 1]][nodes[i]]
                return [item.shapely_polygon for item in prev]
        return []

    def _carriageway(self, lanes: List[PGLane], lane_i: int) -> BaseGeometry:
        polys: List[BaseGeometry] = []
        if lane_i == 0:
            polys.extend(self._previous_polygons(lanes[0]))
        elif lane_i - 1 >= 0:
            polys.extend(self._segment_polygons(lanes[lane_i - 1]))
        polys.extend(self._segment_polygons(lanes[lane_i]))
        if lane_i + 1 < len(lanes):
            polys.extend(self._segment_polygons(lanes[lane_i + 1]))
        return unary_union(polys)

    def _locate(self, lanes: List[PGLane], s: float) -> Tuple[int, float]:
        lane_i = 0
        while lane_i + 1 < len(lanes) and s > lanes[lane_i].length:
            s -= lanes[lane_i].length
            lane_i += 1
        s_clip = min(max(s, 0.0), lanes[lane_i].length)
        return lane_i, s_clip

    def _path_planning(
            self,
            pref: ndarray,
            psiref: ndarray,
            nleft: ndarray,
            nright: ndarray,
            vref: ndarray,
            reachable: bool=True,
        ) -> Tuple[ndarray, ndarray]:
        lanes = self._route_lanes(self._ego)
        s, _ = lanes[0].local_coordinates(self._ego.position)
        lane_i = 0

        if reachable:
            vprof = self._reachable_speed_profile(float(self._ego.speed))
        else:
            vprof = np.full(self._T + 1, self._vref, dtype=float)

        for i in range(self._T + 1):
            lane_i, s_clip = self._locate(lanes, s)
            lane = lanes[lane_i]
            pref[i] = lane.position(s_clip, 0.0)
            psiref[i, 0] = lane.heading_theta_at(s_clip)
            pavement = self._carriageway(lanes, lane_i)
            nleft[i, 0], nright[i, 0] = self._clearance(pref[i], psiref[i, 0], pavement)
            vref[i, 0] = vprof[i]
            s += vprof[i] * self._delta_t
        return pref, psiref, nleft, nright, vref

    def sample_route(
            self,
            rd_pref: ndarray,
            rd_psi: ndarray,
            rd_nleft: ndarray,
            rd_nright: ndarray,
        ) -> Tuple[ndarray, ndarray, ndarray, ndarray]:
        lanes = self._route_lanes(self._ego)
        s0, _ = lanes[0].local_coordinates(self._ego.position)
        route_len = float(sum(lane.length for lane in lanes))
        s_begin = max(0.0, float(s0) - self._pad)
        s_end = min(
            route_len,
            float(s0) + max(float(self._ego.speed), self._vref) * self._T * self._delta_t + self._pad,
        )

        for i in range(self._nrd):
            s = min(s_begin + i * self._ds, s_end)
            lane_i, s_clip = self._locate(lanes, s)
            lane = lanes[lane_i]
            rd_pref[i] = lane.position(s_clip, 0.0)
            rd_psi[i, 0] = lane.heading_theta_at(s_clip)
            pavement = self._carriageway(lanes, lane_i)
            rd_nleft[i, 0], rd_nright[i, 0] = self._clearance(rd_pref[i], rd_psi[i, 0], pavement)
        return rd_pref, rd_psi, rd_nleft, rd_nright
```

`_clearance`、`_route_lanes`、`_scene_traffic` 可以保持不动。

### 2. `examples/metadrive-parallel/experiments/ct-br-mle/env/worker.py`

`get_transitor_data` 里补上路线采样：

```python
            elif cmd == 'get_transitor_data':
                pref    = buffers['_prefs'][rank]
                psiref  = buffers['_psirefs'][rank]
                nleft   = buffers['_nlefts'][rank]
                nright  = buffers['_nrights'][rank]
                vref    = buffers['_vrefs'][rank]
                rd_pref = buffers['_rd_prefs'][rank]
                rd_psi  = buffers['_rd_psis'][rank]
                rd_nleft = buffers['_rd_nlefts'][rank]
                rd_nright = buffers['_rd_nrights'][rank]
                pos     = buffers['_poses'][rank]
                heading = buffers['_headings'][rank]
                length  = buffers['_lengths'][rank]
                width   = buffers['_widths'][rank]
                mask    = buffers['_masks'][rank]
                vid     = buffers['_vids'][rank]

                pref, psiref, nleft, nright, vref = transitor._path_planning(pref, psiref, nleft, nright, vref)
                transitor.sample_route(rd_pref, rd_psi, rd_nleft, rd_nright)
                pos, heading, length, width, mask = transitor._predict_traffic_info(pos, heading, length, width, mask, vid)
                result = 'ready'
```

### 3. `examples/metadrive-parallel/experiments/ct-br-mle/env/parallel.py`

构造函数增加 `nrd: int = 80`，并保存 `self._nrd = nrd`。

`recv_transitor` 改为：

```python
        env_ids.sort()
        return self._prefs.copy()[env_ids], self._psirefs.copy()[env_ids], self._nlefts.copy()[env_ids], self._nrights.copy()[env_ids], self._vrefs.copy()[env_ids], \
        self._rd_prefs.copy()[env_ids], self._rd_psis.copy()[env_ids], self._rd_nlefts.copy()[env_ids], self._rd_nrights.copy()[env_ids], \
        self._poses.copy()[env_ids], self._headings.copy()[env_ids], self._lengths.copy()[env_ids], self._widths.copy()[env_ids], self._masks.copy()[env_ids]
```

共享内存增加：

```python
            '_rd_prefs':    ((self._num, self._nrd, 2), np.float32),
            '_rd_psis':     ((self._num, self._nrd, 1), np.float32),
            '_rd_nlefts':   ((self._num, self._nrd, 1), np.float32),
            '_rd_nrights':  ((self._num, self._nrd, 1), np.float32),
```

同时声明：

```python
        self._rd_prefs: ndarray
        self._rd_psis: ndarray
        self._rd_nlefts: ndarray
        self._rd_nrights: ndarray
```

### 4. `examples/metadrive-parallel/experiments/ct-br-mle/system.py`

`MetaDriveBarrier` 增加车身采样点和道路投影，并替换原来的道路 CBF。车辆椭圆部分不动。`_get_gamma` 先保持原输入，避免 `epoch_199.pt` 的 Gamma 特征分布被一起改掉。

```python
        self._road_margin = road_margin
        self._nh = self._nb - 2
        lon = torch.tensor(
            [0.5, 0.5, -0.5, -0.5, 0.5, -0.5, 0.0, 0.0],
            device=device, dtype=dtype,
        ) * L
        lat = torch.tensor(
            [0.5, -0.5, 0.5, -0.5, 0.0, 0.0, 0.5, -0.5],
            device=device, dtype=dtype,
        ) * W
        self.register_buffer('_body_lon', lon, persistent=False)
        self.register_buffer('_body_lat', lat, persistent=False)

    def _body_points(self, p: Tensor, psi: Tensor) -> Tensor:
        c, s = torch.cos(psi), torch.sin(psi) # (T+1, 1)
        lon = self._body_lon.view(1, -1)
        lat = self._body_lat.view(1, -1)
        x = p[:, 0:1] + lon * c - lat * s
        y = p[:, 1:2] + lon * s + lat * c
        return torch.stack([x, y], dim=-1) # (T+1, 8, 2)

    def _project_route(
            self,
            q: Tensor,
            rd_pref: Tensor,
            rd_psi: Tensor,
            rd_nleft: Tensor,
            rd_nright: Tensor,
        ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        a = rd_pref[:-1]
        b = rd_pref[1:]
        ab = b - a
        ab2 = ab.square().sum(dim=-1).clamp_min(1e-8)

        aq = q.unsqueeze(-2) - a
        tau = ((aq * ab).sum(dim=-1) / ab2).clamp(0.0, 1.0)
        proj = a + tau.unsqueeze(-1) * ab
        seg = (q.unsqueeze(-2) - proj).square().sum(dim=-1).argmin(dim=-1)

        tau_g = tau.gather(-1, seg.unsqueeze(-1)).squeeze(-1)
        pref = a[seg] + tau_g.unsqueeze(-1) * ab[seg]
        psi0 = rd_psi[:-1][seg]
        psi1 = rd_psi[1:][seg]
        dpsi = torch.atan2(torch.sin(psi1 - psi0), torch.cos(psi1 - psi0))
        psiref = psi0 + tau_g.unsqueeze(-1) * dpsi
        nleft = rd_nleft[:-1][seg] + tau_g.unsqueeze(-1) * (rd_nleft[1:][seg] - rd_nleft[:-1][seg])
        nright = rd_nright[:-1][seg] + tau_g.unsqueeze(-1) * (rd_nright[1:][seg] - rd_nright[:-1][seg])
        return pref, psiref, nleft, nright

    def _road_barrier(self, p: Tensor, psi: Tensor, params: Dict[str, Any]) -> Tuple[Tensor, Tensor]:
        q = self._body_points(p, psi)
        pref, psiref, nleft, nright = self._project_route(
            q,
            params.get('rd_pref'),
            params.get('rd_psi'),
            params.get('rd_nleft'),
            params.get('rd_nright'),
        )
        c, s = torch.cos(psiref), torch.sin(psiref)
        delta = q - pref
        en = -s * delta[..., 0:1] + c * delta[..., 1:2]
        h_left = (nleft - self._road_margin - en).amin(dim=1)
        h_right = (nright - self._road_margin + en).amin(dim=1)
        return h_left, h_right
```

`_define_barrier_function` 的道路部分改成：

```python
        h_left, h_right = self._road_barrier(p, psi, params)
        return torch.concat([
            hvc,
            h_left,
            h_right,
        ], dim=-1)
```

原来的

```python
        pref: Tensor   = params.get('pref')[t]
        psiref: Tensor = params.get('psiref')[t]
        nleft: Tensor  = params.get('nleft')[t]
        nright: Tensor = params.get('nright')[t]
```

车辆障碍仍不需要；道路项改为读取 `rd_pref/rd_psi/rd_nleft/rd_nright`，不要再按时间下标 `t` 取截面。`pref/psiref` 继续留给代价函数做轨迹跟踪。

### 5. `examples/metadrive-parallel/experiments/ct-br-mle/perf-mle.py`

环境构造加上 `nrd=80`：

```python
    env = ParallelEnv(
        num = bsz,
        config = get_config(bsz, start_seed, False),
        nu = nu,
        T = T,
        delta_t = delta_t,
        vref = vref,
        nobs = nobs,
        aref = aref,
        seeds = seeds,
        nrd = 80,
    )
```

取数和参数改成：

```python
        prefs, psirefs, nlefts, nrights, vrefs, rd_prefs, rd_psis, rd_nlefts, rd_nrights, poses, headings, lengths, widths, masks = env.recv_transitor()
        prefs, psirefs, nlefts, nrights, vrefs, rd_prefs, rd_psis, rd_nlefts, rd_nrights, poses, headings, lengths, widths, masks = np2ts(
            prefs, psirefs, nlefts, nrights, vrefs, rd_prefs, rd_psis, rd_nlefts, rd_nrights, poses, headings, lengths, widths, masks,
            device=device, dtype=dtype,
        )

        pctn = {
            'cost': {'pref': (prefs, 0), 'psiref': (psirefs, 0), 'vref': (vrefs, 0)},
            'barrier': {
                'pvc': (poses, 0), 'psivc': (headings, 0), 'lenvc': (lengths, 0), 'widvc': (widths, 0), 'maskvc': (masks, 0),
                'pref': (prefs, 0), 'psiref': (psirefs, 0), 'nleft': (nlefts, 0), 'nright': (nrights, 0),
                'rd_pref': (rd_prefs, 0), 'rd_psi': (rd_psis, 0), 'rd_nleft': (rd_nlefts, 0), 'rd_nright': (rd_nrights, 0),
            },
        }
```

`nleft/nright` 仍传给 barrier，是因为 `_get_gamma` 暂时继续用旧的中心截面特征。

这版之后，道路约束检查的是车身采样点到局部边界的间隙，常数 `road_margin=0.15` 继续保留。动力学误差、线宽和三维姿态先不单独建模。