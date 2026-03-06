from __future__ import annotations

from dataclasses import dataclass

from sf6rl.env.adapter import GameState, MAX_DRIVE, MAX_HP


@dataclass
class RewardWeights:
    hp_coef: float = 1.0
    drive_coef: float = 0.2
    spacing_coef: float = 0.02
    win_bonus: float = 1.0
    lose_penalty: float = -1.0


class ShapedReward:
    def __init__(self, weights: RewardWeights) -> None:
        self.w = weights

    def __call__(self, prev: GameState, curr: GameState, terminated: bool, info: dict[str, object]) -> float:
        hp_loss_self = max(0.0, prev.hp_p1 - curr.hp_p1) / MAX_HP
        hp_loss_opp = max(0.0, prev.hp_p2 - curr.hp_p2) / MAX_HP
        hp_term = self.w.hp_coef * (hp_loss_opp - hp_loss_self)

        drive_loss_self = max(0.0, prev.drive_p1 - curr.drive_p1) / MAX_DRIVE
        drive_loss_opp = max(0.0, prev.drive_p2 - curr.drive_p2) / MAX_DRIVE
        drive_term = self.w.drive_coef * (drive_loss_opp - drive_loss_self)

        spacing_target_low, spacing_target_high = 0.15, 0.45
        in_good_range = spacing_target_low <= curr.distance <= spacing_target_high
        spacing_term = self.w.spacing_coef if in_good_range else -0.5 * self.w.spacing_coef

        terminal_term = 0.0
        if terminated:
            winner = str(info.get("winner", "none"))
            if winner == "p1":
                terminal_term = self.w.win_bonus
            elif winner == "p2":
                terminal_term = self.w.lose_penalty
            else:
                hp_diff = (curr.hp_p1 - curr.hp_p2) / MAX_HP
                terminal_term = 0.2 * hp_diff

        reward = hp_term + drive_term + spacing_term + terminal_term
        return float(max(-2.0, min(2.0, reward)))
