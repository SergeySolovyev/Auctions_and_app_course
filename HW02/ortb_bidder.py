"""
ORTB1 autobidding algorithm for the BAT benchmark.

Implements the bidding formula from Zhang et al. (KDD 2014):
    bid = sqrt(c / lambda_ * CTR * obj + c^2) - c

where:
    c       -- base cost parameter (hyperparameter)
    lambda_ -- Lagrange multiplier controlling budget pacing (hyperparameter)
    CTR     -- estimated click-through rate
    obj     -- objective weight (1 for click maximization, CVR for conversions)
"""

import math
from typing import Dict

from simulator.model.bidder import _Bidder
from simulator.simulation.modules import History


class ORTB1Bidder(_Bidder):
    """Bidder using the ORTB1 formula with budget-pacing feedback."""

    default_params = {
        "c": 5.0,
        "lambda_": 1e-3,
        "obj": 1.0,
        "cold_start_ctr": 0.05,
        "cold_start_bid_frac": 0.1,
        "lambda_update_rate": 0.1,
    }

    def __init__(self, params: dict = None):
        super().__init__()
        params = params or {}
        self.c = params.get("c", self.default_params["c"])
        self.lambda_ = params.get("lambda_", self.default_params["lambda_"])
        self.obj = params.get("obj", self.default_params["obj"])
        self.cold_start_ctr = params.get(
            "cold_start_ctr", self.default_params["cold_start_ctr"]
        )
        self.cold_start_bid_frac = params.get(
            "cold_start_bid_frac", self.default_params["cold_start_bid_frac"]
        )
        self.lambda_update_rate = params.get(
            "lambda_update_rate", self.default_params["lambda_update_rate"]
        )
        self._initial_lambda = self.lambda_

    def place_bid(
        self, bidding_input_params: Dict[str, any], history: History
    ) -> float:
        initial_balance = bidding_input_params["initial_balance"]
        balance = bidding_input_params["balance"]
        campaign_start = bidding_input_params["campaign_start_time"]
        campaign_end = bidding_input_params["campaign_end_time"]
        curr_time = bidding_input_params["curr_time"]

        # Cold start: return a fraction of the budget as the first bid
        if len(history.rows) == 0:
            return initial_balance * self.cold_start_bid_frac

        # Estimate CTR from campaign history
        ctr = self._estimate_ctr(history)

        # Update lambda based on budget pacing
        self._update_lambda(
            balance, initial_balance, campaign_start, campaign_end, curr_time
        )

        # ORTB1 formula: bid = sqrt(c / lambda * CTR * obj + c^2) - c
        c = self.c
        lam = self.lambda_
        inner = (c / lam) * ctr * self.obj + c ** 2
        bid = math.sqrt(max(inner, 0.0)) - c
        bid = max(bid, 0.0)

        return bid

    def _estimate_ctr(self, history: History) -> float:
        """Estimate CTR from accumulated clicks and visibility in history."""
        total_clicks = 0.0
        total_visibility = 0.0
        for row in history.rows:
            clicks_list = row.get("clicks_history", 0)
            if isinstance(clicks_list, (int, float)):
                total_clicks += clicks_list
            else:
                total_clicks += clicks_list
            # Use spend as a proxy for visibility when direct visibility
            # is not stored in history rows. Fall back to counting rows.
            total_visibility += 1

        # Use the campaign-level click count from the latest row if available
        if history.rows:
            last = history.rows[-1]
            total_clicks = last.get("clicks", 0.0)
            total_visibility = len(history.rows)

        if total_visibility <= 0:
            return self.cold_start_ctr
        ctr = total_clicks / max(total_visibility, 1)
        # Clamp to a reasonable range
        return max(min(ctr, 1.0), 1e-6)

    def _update_lambda(
        self,
        balance: float,
        initial_balance: float,
        campaign_start: int,
        campaign_end: int,
        curr_time: int,
    ) -> None:
        """Adjust lambda based on remaining budget vs remaining time."""
        total_duration = campaign_end - campaign_start
        if total_duration <= 0:
            return
        elapsed = curr_time - campaign_start
        time_frac = elapsed / total_duration
        budget_frac = balance / initial_balance if initial_balance > 0 else 0.0

        # If we are spending faster than time passes, increase lambda (bid less)
        # If we are spending slower, decrease lambda (bid more)
        pacing_error = time_frac - budget_frac
        self.lambda_ *= 1.0 + self.lambda_update_rate * pacing_error
        # Keep lambda in a reasonable range
        self.lambda_ = max(self.lambda_, 1e-8)
        self.lambda_ = min(self.lambda_, 1e3)
