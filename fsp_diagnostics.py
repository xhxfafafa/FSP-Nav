"""Evaluation-only FSP-Nav diagnostics. The offline report needs only Python 3.6+."""
import argparse
import json
import math
from collections import Counter, defaultdict
from operator import mul


def _ratio(n, d):
    return n / d if d else None


def _unit(vector):
    norm = math.sqrt(sum(map(mul, vector, vector)))
    return [v / norm for v in vector] if norm else None


class SourceHistory:
    """Per-episode observations, independent of the policy's feature aggregation."""

    def __init__(self, radius, angle_deg=15):
        self.radius = radius
        self.angle = math.radians(angle_deg)
        self.sources = defaultdict(list)

    def observe(self, assignments, position, targets, features):
        updates = []
        for i, ghost in assignments.items():
            # World bearing of the candidate ray, including the observer rotation.
            target = targets[i]
            angle = math.atan2(position[0] - target[0], position[2] - target[2])
            previous = self.sources[ghost]
            duplicate = any(
                sum((x - y) ** 2 for x, y in zip(position, pos)) <= self.radius ** 2
                and math.cos(angle - yaw) >= math.cos(self.angle)
                for pos, yaw, _ in previous
            )
            if duplicate:
                continue
            feature = _unit(features[i])
            distances = []
            for _, _, other in previous:
                if feature is not None and other is not None:
                    similarity = sum(map(mul, feature, other))
                    distances.append(1 - min(1., max(-1., similarity)))
            previous.append((position, angle, feature))
            updates.append(dict(ghost=ghost, candidate=i, bearing=angle,
                                cosine_distances=distances))
        return updates

    def annotate(self, decision, nodes, logits, updates):
        scores = {v: logits[i] for i, v in enumerate(nodes) if v in self.sources}
        best = max(scores.values()) if scores else None
        decision.update(
            stop_logit=logits[0], best_ghost_logit=best,
            margin=logits[0] - best if best is not None else None,
            source_counts={v: len(self.sources[v]) for v in scores},
            new_sources=updates,
        )


def finish_episode(decisions, distances, positions):
    """Position starts at reset and suppresses unchanged positions (e.g. turns)."""
    before = 0
    by_node = {}
    for step in decisions:
        after = step["position_samples_after_action"] - 1
        if not before <= after < len(distances):
            raise ValueError("Invalid position sample boundary")
        if any(abs(x - y) > 1e-4 for x, y in zip(positions[before], step["position"])):
            raise ValueError("Planning pose does not match trajectory at step %s" % step["step"])
        step["distance_before"] = distances[before]
        by_node[step["current_node"]] = distances[before]
        if "selected_stop_node" in step:
            step["selected_stop_distance"] = by_node[step["selected_stop_node"]]
        before = after
    if before != len(distances) - 1:
        raise ValueError("Incomplete trajectory")


def action(step):
    # Keep the raw policy choice in the trace even when a constraint also fires.
    if step["no_waypoint"]:
        return "no_waypoint"
    if step["planning_limit"]:
        return "planning_limit"
    return "stop" if step["policy_stop"] else "continue"


def band(distance):
    if distance < 1.5:
        return "lt_1.5"
    return "1.5_to_3" if distance <= 3 else "gt_3"


def report(records, bias=0.0, baseline=None):
    seen = set()
    run = None
    counts = Counter(dict.fromkeys([
        "success", "failure", "entered_then_failed", "pass_through_only",
        "continued_near", "closest_continue_lt_1.5", "closest_continue_1.5_to_3",
        "left_after_other_stop", "selected_inside_finished_outside", "selected_outside",
    ], 0))
    paired = Counter(dict.fromkeys([
        "rescued", "lost", "continued_near_failures", "rescued_continued_near",
        "first_continue_successes", "lost_first_continue",
    ], 0))
    first = defaultdict(Counter)
    by_distance = defaultdict(Counter)
    groups = defaultdict(Counter)
    sources = Counter()
    end_reasons = Counter()
    for record in records:
        if run is None:
            run = record["run"]
        if run != record["run"]:
            raise ValueError("Mismatched checkpoint, split or evaluation settings")
        ep = record["episode_id"]
        if ep in seen:
            raise ValueError("Duplicate episode: %s" % ep)
        seen.add(ep)
        steps = record["decisions"]
        last = steps[-1]
        distances = record["distance_to_goal_by_position"]
        success = distances[-1] <= 3
        if baseline is not None:
            if ep not in baseline:
                raise ValueError("Episode missing from baseline: %s" % ep)
            base_success, base_spl, continued, first_continue = baseline[ep]
            paired["rescued"] += int(success and not base_success)
            paired["lost"] += int(base_success and not success)
            paired["continued_near_failures"] += int(continued and not base_success)
            paired["rescued_continued_near"] += int(continued and not base_success and success)
            paired["first_continue_successes"] += int(first_continue and base_success)
            paired["lost_first_continue"] += int(first_continue and base_success and not success)
            paired["spl_delta_sum"] += record["spl"] - base_spl
        outcome = "success" if success else "failure"
        counts[outcome] += 1
        counts["spl_sum"] += record["spl"]
        reason = action(last)
        end_reasons["environment" if reason == "continue" else reason] += 1
        near = [s for s in steps if s["distance_before"] <= 3]
        if near:
            distance_band = band(near[0]["distance_before"])
            by_distance[distance_band]["episodes"] += 1
            by_distance[distance_band]["successes"] += int(success)
            by_distance[distance_band]["active_stops"] += int(action(near[0]) == "stop")
            key = outcome + "/" + distance_band
            for name in (key, outcome + "/all"):
                first[name][action(near[0])] += 1
        if not success and min(distances) <= 3:
            counts["entered_then_failed"] += 1
            if not near:
                counts["pass_through_only"] += 1
            continued = [s["distance_before"] for s in near if action(s) == "continue"]
            if continued:
                counts["continued_near"] += 1
                counts["closest_continue_" + band(min(continued))] += 1
            if last["distance_before"] <= 3 and "selected_stop_node" in last:
                if last["selected_stop_node"] != last["current_node"]:
                    counts["left_after_other_stop"] += 1
                    if last["selected_stop_distance"] <= 3:
                        counts["selected_inside_finished_outside"] += 1
                    else:
                        counts["selected_outside"] += 1

        unique = {}
        for step in steps:
            active = step["source_counts"]
            unique.update(active)
            sources["steps"] += 1
            sources["multi_steps"] += int(any(n >= 2 for n in active.values()))
            if action(step) == "continue":
                sources["choices"] += 1
                sources["multi_choices"] += int(active[step["selected_ghost"]] >= 2)
            for obs in step["new_sources"]:
                pairs = obs["cosine_distances"]
                sources["pairs"] += len(pairs)
                sources["distance_sum"] += sum(pairs)
            group = groups[outcome + "/" + band(step["distance_before"])]
            group[action(step)] += 1
            if action(step) in ("stop", "continue"):
                group["free_steps"] += 1
                group["candidate_sum"] += len(active)
                group["margin_sum"] += step["margin"]
                group["probability_sum"] += step.get("fsp", step)["stop_probability"]
                group["bias_flips"] += int((step["margin"] + bias >= 0) != (step["margin"] >= 0))
        sources["ghosts"] += len(unique)
        sources["multi_ghosts"] += sum(n >= 2 for n in unique.values())

    if not seen:
        raise ValueError("No episodes")
    for group in by_distance.values():
        group["success_rate"] = group["successes"] / group["episodes"]
        group["active_stop_rate"] = group["active_stops"] / group["episodes"]
    for group in first.values():
        group["episodes"] = sum(group.values())
        group["active_stop_rate"] = _ratio(group["stop"], group["episodes"])
        group["stop_rate_when_free"] = _ratio(group["stop"], group["stop"] + group["continue"])
    for group in groups.values():
        for field in ("candidate", "margin", "probability"):
            group["mean_" + field] = _ratio(group.pop(field + "_sum", 0), group["free_steps"])
    for field in ("steps", "choices", "ghosts"):
        sources["multi_" + field + "_rate"] = _ratio(sources["multi_" + field], sources[field])
    sources["mean_cosine_distance"] = _ratio(sources.pop("distance_sum", 0), sources["pairs"])
    result = dict(run=run, episodes=len(seen), sr=counts["success"] / len(seen),
                  spl=counts.pop("spl_sum") / len(seen), outcomes=counts,
                  ending=end_reasons, first_near=first, first_by_distance=by_distance, decisions=groups,
                  offline_stop_bias=bias, sources=sources)
    if baseline is not None:
        if len(seen) != len(baseline):
            raise ValueError("Episode sets differ from baseline")
        paired["sr_delta"] = (paired["rescued"] - paired["lost"]) / len(seen)
        paired["spl_delta"] = paired.pop("spl_delta_sum") / len(seen)
        result["paired"] = paired
    return result


def read_records(paths):
    for path in paths:
        with open(path, encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                record = json.loads(line)
                if "run" not in record:
                    raise ValueError("%s:%d: expected FSP_TRACE_P0 data" % (path, number))
                yield record


def compare(paths, baseline_paths, bias):
    baseline = {}
    settings = None
    for record in read_records(baseline_paths):
        run = record["run"]
        if run["stop_bias"] != 0 or "stop_mode" in run or (settings is not None and run != settings):
            raise ValueError("Expected one unbiased baseline evaluation")
        settings = run
        ep = record["episode_id"]
        if ep in baseline:
            raise ValueError("Duplicate baseline episode: %s" % ep)
        near = [action(s) for s in record["decisions"] if s["distance_before"] <= 3]
        baseline[ep] = (record["distance_to_goal_by_position"][-1] <= 3, record["spl"],
                        "continue" in near, bool(near) and near[0] == "continue")
    result = report(read_records(paths), bias, baseline)
    comparable = dict(result["run"], stop_bias=0)
    comparable.pop("stop_mode", None)
    comparable.pop("stop_weights", None)
    if comparable != settings:
        raise ValueError("Only the stop policy may differ between the two evaluations")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="P0 JSONL files for one evaluation")
    parser.add_argument("--baseline", nargs="+", help="unbiased P0 JSONL files for paired comparison")
    parser.add_argument("--bias", type=float, default=0.0,
                        help="offline STOP logit shift, for counting decision changes only")
    args = parser.parse_args()
    result = (compare(args.paths, args.baseline, args.bias) if args.baseline
              else report(read_records(args.paths), args.bias))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
