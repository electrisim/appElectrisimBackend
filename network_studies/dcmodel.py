"""Linear (DC) model of the network from the last AC load flow: PTDF, LODF and base flows.

Built from the branch and bus tables pandapower prepared for the solver, so transformer ratios,
parallel lines and three-winding transformers (as three branches at a star point) are included.
"""
from __future__ import annotations

import numpy as np
import pandapower as pp

from .common import StudyError

F_BUS, T_BUS, BR_X, TAP, PF, PT = 0, 1, 3, 8, 13, 15


class DcModel:
    def __init__(self, ctx, net=None):
        import pandapower_electrisim as pe
        net = ctx.net if net is None else net
        # The pandapower solver is asked for by name: lightsim2grid leaves no internal tables behind.
        kwargs = dict(calculate_voltage_angles=True, lightsim2grid=False, **pe._electrisim_enforce_q_lims_kw(net))
        try:
            pp.runpp(net, **kwargs)
        except Exception:
            ctx.solve(net)
            try:
                pp.runpp(net, init='results', max_iteration=50, **kwargs)
            except Exception as exc:
                raise StudyError(f"The load flow of the network does not converge, so it cannot be linearised. ({exc})")
        self.net = net
        internal = net._ppc['internal']
        self.internal = internal
        branch = np.real(internal['branch'])
        self.f = branch[:, F_BUS].astype(int)
        self.t = branch[:, T_BUS].astype(int)
        x = branch[:, BR_X].copy()
        tap = np.where(branch[:, TAP] == 0, 1.0, branch[:, TAP])
        x[np.abs(x) < 1e-8] = 1e-8
        self.b = 1.0 / (x * tap)
        self.n_bus = internal['bus'].shape[0]
        self.n_br = len(self.f)
        self.ref = np.atleast_1d(internal['ref']).astype(int)
        self.base_mva = float(internal['baseMVA'])
        # mean of both ends: the flow without half of the losses
        self.flow = (branch[:, PF] - branch[:, PT]) / 2.0
        self._row_of = self._map_branches()
        self._ptdf = None

    def _map_branches(self):
        """(table, index, winding) -> row of the solver's branch table."""
        net = self.net
        in_service = np.asarray(net._ppc['internal']['branch_is']).astype(bool)
        position = np.full(len(in_service), -1)
        position[in_service] = np.arange(in_service.sum())
        rows = {}
        for table, (start, end) in net._pd2ppc_lookups['branch'].items():
            if table not in ('line', 'trafo', 'trafo3w', 'impedance'):
                continue
            index = list(net[table].index)
            count = len(index)
            for k in range(start, end):
                winding, i = divmod(k - start, count)
                if position[k] >= 0:
                    rows[(table, int(index[i]), winding)] = int(position[k])
        return rows

    def row(self, table, idx, winding=0):
        return self._row_of.get((table, int(idx), winding))

    def bus_pos(self, bus):
        """Row of a bus in the solver's bus table, or None when it is not supplied."""
        ppc_bus = int(self.net._pd2ppc_lookups['bus'][int(bus)])
        table = np.real(self.net._ppc['bus'])
        internal_id = self._e2i().get(int(table[ppc_bus, 0]))
        return internal_id

    def _e2i(self):
        if not hasattr(self, '_ext_to_int'):
            # Buses out of service or without supply (type 4) are left out of the solver's table.
            table = np.real(self.net._ppc['bus'])
            kept = [int(r[0]) for r in table if int(r[1]) != 4]
            self._ext_to_int = {bus: k for k, bus in enumerate(kept)}
            if len(kept) != self.n_bus:
                raise StudyError("The network could not be linearised (bus numbering).")
        return self._ext_to_int

    @property
    def ptdf(self):
        """MW on each branch (from -> to) per MW injected at each bus and taken out at the slack."""
        if self._ptdf is None:
            incidence = np.zeros((self.n_br, self.n_bus))
            incidence[np.arange(self.n_br), self.f] = 1.0
            incidence[np.arange(self.n_br), self.t] -= 1.0
            bf = self.b[:, None] * incidence
            bbus = incidence.T @ bf
            keep = np.setdiff1d(np.arange(self.n_bus), self.ref)
            out = np.zeros((self.n_br, self.n_bus))
            try:
                out[:, keep] = np.linalg.solve(bbus[np.ix_(keep, keep)].T, bf[:, keep].T).T
            except np.linalg.LinAlgError:
                raise StudyError("Part of the network has no connection to an External Grid.")
            self._ptdf = out
        return self._ptdf

    def lodf_column(self, k):
        """Change of flow on every branch per MW that flowed on branch k before it was switched off.

        None when the outage splits the network (a radial branch).
        """
        h = self.ptdf[:, self.f[k]] - self.ptdf[:, self.t[k]]
        denominator = 1.0 - h[k]
        if abs(denominator) < 1e-6:
            return None
        column = h / denominator
        column[k] = -1.0
        return column

    def flows_after(self, outages, lost_power=()):
        """Branch flows (MW) after switching off branches (rows), or None when that splits the network.

        ``lost_power``: (bus position, MW) of generators that go off as well; the slack takes over.
        """
        k = list(outages)
        base = self.flow - sum((self.ptdf[:, bus] * mw for bus, mw in lost_power), np.zeros(self.n_br))
        if not k:
            return base
        h = self.ptdf[:, self.f[k]] - self.ptdf[:, self.t[k]]
        matrix = np.eye(len(k)) - h[k, :]
        if abs(np.linalg.det(matrix)) < 1e-6:
            return None
        flow = base + h @ np.linalg.solve(matrix, base[k])
        flow[k] = 0.0
        return flow
