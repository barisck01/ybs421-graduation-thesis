from typing import Optional


class AttentionScorer:

    W_EAR = 0.30
    W_HEAD = 0.25
    W_PERCLOS = 0.20
    W_YAWN = 0.15
    W_BLINK = 0.10

    NORMAL_BLINK_MIN = 10.0
    NORMAL_BLINK_MAX = 25.0

    THRESHOLDS = {
        "green": 80,
        "yellow": 50,
        "orange": 30,
        "red": 0,
    }

    def compute(
        self,
        ear: Optional[float],
        ear_threshold: float,
        head_pitch: float = 0.0,
        head_yaw: float = 0.0,
        perclos: float = 0.0,
        yawn_count: int = 0,
        session_duration_s: float = 0.0,
        blink_rate: float = 0.0,
    ) -> int:
        ear_score = 100.0
        if ear is not None and ear_threshold > 0:
            ratio = ear / ear_threshold
            if ratio >= 1.2:
                ear_score = 100.0
            elif ratio >= 1.0:
                ear_score = 70.0 + (ratio - 1.0) * 150.0
            elif ratio >= 0.7:
                ear_score = max(0, (ratio - 0.7) / 0.3 * 70.0)
            else:
                ear_score = 0.0

        head_score = 100.0
        abs_pitch = abs(head_pitch)
        abs_yaw = abs(head_yaw)
        if abs_pitch > 25:
            head_score -= min(50, (abs_pitch - 25) * 3)
        if abs_yaw > 30:
            head_score -= min(50, (abs_yaw - 30) * 2.5)
        head_score = max(0, head_score)

        perclos_norm = perclos if perclos <= 1.0 else perclos / 100.0
        if perclos_norm <= 0.08:
            perclos_score = 100.0
        elif perclos_norm <= 0.15:
            perclos_score = 100 - ((perclos_norm - 0.08) / 0.07) * 50
        elif perclos_norm <= 0.30:
            perclos_score = 50 - ((perclos_norm - 0.15) / 0.15) * 50
        else:
            perclos_score = 0.0

        yawn_score = 100.0
        if session_duration_s > 60:
            yawns_per_min = (yawn_count / session_duration_s) * 60
            if yawns_per_min > 3:
                yawn_score = 0.0
            elif yawns_per_min > 1.5:
                yawn_score = max(0, 100 - (yawns_per_min - 1.5) * 66.7)
            elif yawns_per_min > 0.5:
                yawn_score = 100 - (yawns_per_min - 0.5) * 50

        blink_score = 100.0
        if blink_rate > 0:
            if self.NORMAL_BLINK_MIN <= blink_rate <= self.NORMAL_BLINK_MAX:
                blink_score = 100.0
            elif blink_rate < self.NORMAL_BLINK_MIN:
                blink_score = max(40, blink_rate / self.NORMAL_BLINK_MIN * 100)
            else:
                excess = blink_rate - self.NORMAL_BLINK_MAX
                blink_score = max(20, 100 - excess * 5)

        total = (
            self.W_EAR * ear_score
            + self.W_HEAD * head_score
            + self.W_PERCLOS * perclos_score
            + self.W_YAWN * yawn_score
            + self.W_BLINK * blink_score
        )

        return max(0, min(100, round(total)))

    @staticmethod
    def get_color(score: int) -> str:
        if score >= 80:
            return "green"
        if score >= 50:
            return "yellow"
        if score >= 30:
            return "orange"
        return "red"

    @staticmethod
    def get_label(score: int) -> str:
        if score >= 80:
            return "Alert"
        if score >= 50:
            return "Mild Drowsy"
        if score >= 30:
            return "Drowsy"
        return "Dangerous"
