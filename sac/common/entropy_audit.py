"""Replay-sample statistics for the GRU temperature ablation."""
import math
import torch


class EntropyAudit:
    def __init__(self):
        self.totals = None
        self.updates = self.at_floor = 0

    def record(self, logp, target, span, active, alpha):
        count = active.sum(dim=1, keepdim=True)
        entropy = -logp.float()
        widths = (span.float()*active).sum(dim=1, keepdim=True)
        rows = []
        for k in range(3):
            mask = count == k
            rows.append(torch.stack((mask.sum(), (entropy*mask).sum(),
                                     ((entropy-target)*mask).sum(), (widths*mask).sum())))
        batch = torch.stack(rows).double()
        self.totals = batch if self.totals is None else self.totals + batch
        self.updates += 1
        self.at_floor += alpha <= math.exp(-3) + 1e-7

    def summary(self):
        if not self.updates:
            return {}
        result = {"alpha_floor_fraction": self.at_floor/self.updates}
        totals = self.totals.cpu().tolist()
        total = sum(row[0] for row in totals)
        for k,(n,entropy,gap,width) in enumerate(totals):
            prefix = f"active{k}_"
            result[prefix+"samples"] = int(n)
            result[prefix+"fraction"] = n/total
            if n:
                result[prefix+"entropy"] = entropy/n
                result[prefix+"entropy_minus_target"] = gap/n
                if k:
                    result[prefix+"mean_span"] = width/(n*k)
        return result
