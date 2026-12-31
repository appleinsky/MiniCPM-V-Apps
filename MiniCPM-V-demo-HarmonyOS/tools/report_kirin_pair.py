"""Summarize completed runs from KirinPair.ets (standard library only).

Pass one or more UTF-8 kirin-pair.jsonl files. Keep the inputs for a single
native build together. The optional --csv file does not contain free text.
"""
import argparse
import csv
import itertools
import json
import statistics
from collections import deque
from pathlib import Path

EXPECTED = {
    "copy": "830516", "update": "294067", "recall": "830516",
    "doc24": "266658", "doc24live": "21", "doc64": "279338", "doc64live": "61",
    "audit48": "537608", "audit48live": "17", "audit36": "289846", "audit36live": "9",
}
# The last prompt ("归还三本") does not specify who returns the books.
# Keep it for inspection without adjudicating either interpretation.
ARITHMETIC = {"books": "5", "coins": "7", "add": "12", "multiply": "42", "oranges": "14",
              "zero": "0", "sum": "45", "take": "13", "pairs": "24", "change": "11",
              "divide": "9", "return": None}
OPEN = {f"turn{i}" for i in range(1, 7)} | {"prose1", "prose2"}
CORE = OPEN | {"summary"} | {name for name in EXPECTED if not name.startswith("audit")}
FOLLOW = CORE - {"turn1", "prose1", "prose2", "doc24", "doc64", "copy"}


def meta_opening(answer):
    """Flag a task description in place of an answer for manual review.

    This diagnostic belongs to the fixed direct-answer suite only.
    Do not change generated text or treat topical relevance as a pass.
    """
    text = answer.lstrip(" \n\r\t#*-")
    return int(text.startswith(("思考过程：", "思考过程:", "用户要求", "用户希望",
                                "用户需要", "用户想要", "用户让我", "用户问的是")))


def reused_tail(answer, history):
    """Flag a shared ending for review. A quotation can be intentional."""
    tail = "".join(answer.split())[-12:]
    return int(len(tail) == 12 and sum("\u4e00" <= c <= "\u9fff" for c in tail) >= 5
               and any(tail in text for text in history))


def shared_han_pct(answer, history, width=8):
    """Percentage of Han characters covered by a prior answer's n-grams.

    Keep turns separate. Overlapping matches count each position once.
    Quotations and topic terms need manual review, even at high coverage.
    """
    def han(text):
        return "".join(c for c in text if "\u4e00" <= c <= "\u9fff")

    current = han(answer)
    if len(current) < width or not history:
        return 0.0
    seen = {s[i:i + width] for s in map(han, history)
            for i in range(len(s) - width + 1)}
    covered = end = 0
    for i in range(len(current) - width + 1):
        if current[i:i + width] in seen:
            covered += i + width - max(i, end)
            end = i + width
    return round(100 * covered / len(current), 2)


def validate_arithmetic(batch):
    for route in ("Top-8", "LES2"):
        if [r["case"] for r in batch if r["request"] == route] != list(ARITHMETIC):
            raise ValueError(f"Unexpected {route} arithmetic suite")
    if len(batch) != 2 * len(ARITHMETIC) or any(r["limit"] != 16 for r in batch):
        raise ValueError("Unexpected arithmetic trial count or limit")


def arithmetic_summary(group):
    graded = [r for r in group if ARITHMETIC[r["case"]] is not None]
    if not graded or any(type(r["correct"]) is not bool for r in graded):
        raise ValueError("Missing arithmetic result")
    return dict(correct=sum(r["correct"] for r in graded), total=len(graded),
                errors=[r["case"] for r in graded if not r["correct"]],
                ungraded=len(group) - len(graded), first_ms=statistics.median(r["first"] for r in graded))


def runs(path, repeat=False, probe=False, latest_sustained=False, arithmetic=False):
    with path.open(encoding="utf-8-sig") as stream:
        if not latest_sustained:
            yield from _parse_runs(path, stream, repeat, probe, arithmetic)
            return
        # The device appends successive deployments to the same file.
        # Never fall back to a previous pass when the newest is incomplete.
        tail = [json.loads(line) for line in deque((s for s in stream if s.strip()), maxlen=87)]
    if (len(tail) != 87 or "start" not in tail[0] or tail[0].get("continuation")
            or "completed" not in tail[43] or not tail[43].get("more")
            or not tail[44].get("continuation") or "start" not in tail[44]
            or tail[45].get("initMs") != 0 or tail[2].get("soc") != tail[45].get("soc")
            or "completed" not in tail[-1] or tail[-1].get("more")
            or not tail[0]["start"] <= tail[43]["completed"] <= tail[44]["start"] <= tail[-1]["completed"]):
        raise ValueError("The newest sustained run is incomplete or has inconsistent boundaries")
    batches = list(_parse_runs(path, tail, False, False, False))
    if len(batches) != 2 or any(len(b) != 40 for b in batches):
        raise ValueError("Expected two complete 40-turn passes")
    yield from batches


def _parse_runs(path, stream, repeat, probe, arithmetic):
    batch = None
    for line in stream:
        if isinstance(line, str):
            if not line.strip():
                continue
            data = json.loads(line)
        else:
            data = line
        if "error" in data:
            raise ValueError(f"{path.name} reports a benchmark error")
        if "start" in data:
            if batch is not None:
                raise ValueError("Incomplete run before next start")
            batch, started, soc, init = [], data["start"], None, None
            history = []
            allowance = None
        elif "delayGranted" in data or "delayDenied" in data:
            allowance = data.get("allowance", 0)
        elif "initMs" in data:
            soc, init = data["soc"], data["initMs"]
        elif "name" in data:
            if batch is None or not soc:
                raise ValueError("Missing start or initialization")
            v = data["metrics"]
            if (v["phase"] != "done" or data["first"] <= 0 or v["output"] < 1
                    or v["cached"] + v["computed"] != v["input"]
                    or (v["output"] > 1 and v["decodeTps"] <= 0)):
                raise ValueError(f"Invalid telemetry for {data['name']}")
            prof = json.loads(v["profile"])
            count, _, projection, cpu, wait = prof["verifyByRows"][1][:5]
            pre, dec = prof["prefTotal"], prof["decUfs"]
            name = data["name"]
            repeated, shared = 0, ""
            if name.startswith("turn"):
                if name == "turn1":
                    history.clear()
                if v["output"] < data["limit"]:
                    repeated = reused_tail(data["answer"], history)
                shared = shared_han_pct(data["answer"], history)
                history.append("".join(data["answer"].split()))
            expected = "5" if (repeat or probe) and name == "short" else EXPECTED.get(name)
            if arithmetic:
                expected = ARITHMETIC.get(name)
            batch.append(dict(
                soc=soc, run=started, turn=len(batch)+1, init_ms=init if not batch else "",
                request="LES2" if data["les2"] else "Top-8", case=name,
                first=data["first"], mode=v["mode"], cached=v["cached"],
                new=v["computed"], engine=v["prefillMs"], output=v["output"],
                tps=v["decodeTps"], end=prof["endCause"], pairs=count, proj=projection,
                moe=cpu, wait=wait, rounds=prof["rounds"], io=prof["decPerRd"]["io"],
                cap=dec["capExp"], rss=v["rss"], nap_bg=prof["napBgSamples"],
                wall_ms=data["ms"], sched=prof["schedSamples"], rows=prof["verifyRows"],
                pre_stage=pre["stg"], nap=prof["napSamples"], sched_unknown=prof["schedUnknown"],
                df_verified=prof["dfVerified"], df_accepted=prof["dfAccepted"],
                snapshot_ms=prof["snapshotMs"], checkpoints=prof["tailSaves"],
                background=prof.get("backgroundSamples", ""), threads_end=prof["napThreads"],
                delay_ms=allowance if allowance is not None else "",
                cold=dec["coldReads"], pref=dec["prefReads"], read_ms=dec["avgPreadMs"],
                cpu_tail=prof["cpuTailMs"], waves=prof["cpuWaves"], singles=prof["cpuSingles"],
                pre_tail=prof["prefTailMs"], pre_waves=prof["prefWaves"], pre_io=pre["io"],
                pre_cpu=pre["moeCpu"], pre_cold=pre["coldReads"], pre_spec=pre["prefReads"],
                pre_read_ms=pre["avgPreadMs"], pre_npu_wait=pre["moeNpuW"],
                head_reviews=prof.get("headReviews", ""), reused_rows=prof.get("reusedRows", ""),
                recovery_rounds=prof.get("recoveryRounds", ""), quick_starts=prof.get("quickStarts", ""),
                pair_offers=prof.get("pairOffers", ""), pair_hits=prof.get("pairHits", ""),
                history_offered=prof.get("historyOffered", ""), history_hits=prof.get("historyHits", ""),
                omitted=prof.get("omitted", ""), omitted_hits=prof.get("omittedHits", ""),
                prompt_promotions=prof.get("promptPromotions", ""),
                light_les_rows=prof.get("lightLesRows", ""), mid_samples=prof.get("midSamples", ""),
                long_q2_rows=prof.get("longQ2Rows", ""), checked_q2=prof.get("checkedQ2", ""),
                failed_q2=prof.get("failedQ2", ""),
                guarded_rounds=prof.get("guardedRounds", ""),
                pressure_rounds=prof.get("pressureRounds", ""), throttled=prof.get("throttled", ""),
                draft_only=prof.get("dfAnchorOnly", ""), ar_rounds=prof.get("arFallbackRounds", ""),
                extra_reviews=prof.get("extraReviews", ""), adaptive_layers=prof.get("adaptiveLayers", ""),
                adaptive_pct_sum=prof.get("adaptivePct", ""), extra_promotions=prof.get("extraPromotions", ""),
                wide_reads=pre.get("wideReads", ""), keep_slots=pre.get("keepSlots", ""), swap_mb=pre.get("swapMB", ""),
                avail_mb=pre.get("availMB", ""),
                pre_gdn=pre["gdn"], pre_hc=pre["hc"], pre_proj=pre["prj"],
                limit=data["limit"], stop_checks=prof["earlyChecks"], rescues=prof["earlyRescues"],
                clause_checks=prof["clauseChecks"], replay_rows=prof["replayRows"], replay_ms=prof["replayMs"],
                stop_in_block=prof["stopInBlock"], already_reading=prof["alreadyReading"],
                reused_early_tail=repeated, shared_han_pct=shared,
                meta_opening=meta_opening(data["answer"]),
                correct=(data["answer"].strip() == expected) if expected is not None else "",
            ))
        elif "completed" in data:
            if not batch:
                raise ValueError("Missing turns")
            if arithmetic:
                validate_arithmetic(batch)
                yield batch
                batch = None
                continue
            if probe:
                if allowance is None:
                    raise ValueError("Missing transient task result")
                validate_probe(batch)
                yield batch
                batch = None
                continue
            if repeat:
                order = [f"turn{i}" for i in range(1, 7)] + ["short"]
                if (any(r["request"] != "LES2" for r in batch)
                        or [r["case"] for r in batch] != order * 3
                        or [r["limit"] for r in batch if r["case"] == "turn6"] != [80, 160, 224]):
                    raise ValueError("Unexpected LES2 repeat suite")
                yield batch
                batch = None
                continue
            for request in ("Top-8", "LES2"):
                names = [r["case"] for r in batch if r["request"] == request]
                if not CORE.issubset(names) or len(names) != len(set(names)):
                    raise ValueError(f"Missing or repeated case in {request}")
            for case in ("audit36", "audit48"):
                count = sum(r["case"] in (case, case + "live") for r in batch)
                if count not in (0, 4):
                    raise ValueError(f"Missing audit turn for {case}")
            yield batch
            batch = None
    if batch is not None:
        raise ValueError(f"Incomplete final run in {path.name}")


def verify_cost(rows):
    """Separate generation workloads without counting the prompt's first token."""
    generated = sum(r["output"] - 1 for r in rows)
    rounds = sum(r["rounds"] for r in rows)
    seconds = sum((r["output"] - 1) / r["tps"] for r in rows if r["output"] > 1)
    return dict(generated=generated, rounds=rounds, rows=sum(r["rows"] for r in rows),
                rounds_per100=100 * rounds / generated if generated else None,
                decode=generated / seconds if seconds else None)


def document_pair_ms(rows):
    """Mean wall time of complete document + immediate question pairs."""
    total = count = 0
    for i, r in enumerate(rows):
        if r["case"] not in ("doc24", "doc64"):
            continue
        if i + 1 == len(rows):
            return None
        nxt = rows[i + 1]
        if (nxt["case"] != r["case"] + "live"
                or any(r.get(k) != nxt.get(k) for k in ("request", "soc", "build", "run"))
                or any(v.get("wall_ms", "") == "" for v in (r, nxt))):
            return None
        total += r["wall_ms"] + nxt["wall_ms"]
        count += 1
    return total / count if count else None


def summary(group):
    rows = [r for r in group if r["case"] in CORE]
    numeric = [r["correct"] for r in group if r["case"] in EXPECTED]
    follow = [r for r in rows if r["case"] in FOLLOW]
    seconds = sum((r["output"] - 1) / r["tps"] for r in rows if r["output"] > 1)
    pairs = sum(r["pairs"] for r in rows)
    documents = [r for r in rows if r["case"] in ("doc24", "doc64")]
    chain = [r for r in follow if r["case"].startswith("turn")]
    after_doc = [r for r in follow if r["case"] in ("doc24live", "doc64live")]
    retained = [r["keep_slots"] for r in after_doc if r.get("keep_slots", "") != ""]
    rounds = max(1, sum(r["rounds"] for r in rows))
    tokens = sum(r["output"] - 1 for r in rows)
    waves = sum(r["waves"] for r in rows)
    tail = sum(r["cpu_tail"] for r in rows)
    audit = [r for r in group if r["case"] in ("audit36", "audit48")]
    shared = [r.get("shared_han_pct", "") for r in chain]
    slow_follow = [r for r in follow if r["pre_read_ms"] > 5 and r["pre_cold"] >= 48]
    adaptive = [r for r in documents if r.get("adaptive_layers") and r.get("adaptive_pct_sum")]

    def total_if_present(field):
        # Earlier telemetry exports did not yet include stop review.
        if any(r.get(field, "") == "" for r in rows):
            return None
        return sum(r[field] for r in rows)

    result = dict(
        core=len(rows), prefill=1000 * sum(r["new"] for r in rows) / sum(r["engine"] for r in rows),
        decode=sum(r["output"] - 1 for r in rows) / seconds if seconds else None,
        follow_ms=statistics.median(r["first"] for r in follow),
        live=sum(r["mode"] == "live" for r in follow),
        follow_count=len(follow), pairs=pairs, numeric_correct=sum(numeric), numeric_count=len(numeric),
        reused_early_tails=sum(r.get("reused_early_tail", 0) for r in rows),
        chain_meta_openings=(sum(r["meta_opening"] for r in chain)
                             if all(r.get("meta_opening", "") != "" for r in chain) else None),
        max_shared_han_pct=max(shared) if shared and "" not in shared else None,
        generated=tokens,
        open_cost=verify_cost([r for r in rows if r["case"] in OPEN]),
        numeric_cost=verify_cost([r for r in rows if r["case"] in EXPECTED]),
        verify_rounds=sum(r["rounds"] for r in rows),
        verify_rows=sum(r["rows"] for r in rows),
        replay_rows=total_if_present("replay_rows"),
        replay_ms=total_if_present("replay_ms"),
        head_reviews=total_if_present("head_reviews"),
        reused_rows=total_if_present("reused_rows"),
        extra_reviews=total_if_present("extra_reviews"),
        recovery_rounds=total_if_present("recovery_rounds"),
        quick_starts=total_if_present("quick_starts"),
        pair_offers=total_if_present("pair_offers"), pair_hits=total_if_present("pair_hits"),
        history_offered=total_if_present("history_offered"), history_hits=total_if_present("history_hits"),
        omitted=total_if_present("omitted"), omitted_hits=total_if_present("omitted_hits"),
        light_les_rows=total_if_present("light_les_rows"),
        guarded_rounds=total_if_present("guarded_rounds"),
        pressure_rounds=total_if_present("pressure_rounds"), throttled=total_if_present("throttled"),
        draft_only=total_if_present("draft_only"), ar_rounds=total_if_present("ar_rounds"),
        adaptive_budget_pct=(sum(r["adaptive_pct_sum"] for r in adaptive) /
                             sum(r["adaptive_layers"] for r in adaptive)) if adaptive else None,
        slow_follow_count=len(slow_follow),
        slow_follow_ms=statistics.median(r["first"] for r in slow_follow) if slow_follow else None,
        slow_follow_io_ms=statistics.mean(r["pre_io"] for r in slow_follow) if slow_follow else None,
        draft_accept_pct=(100 * sum(r["df_accepted"] for r in rows) /
                          max(1, sum(r["df_verified"] for r in rows))
                          if all("df_verified" in r for r in rows) else None),
        rounds_per100=100 * sum(r["rounds"] for r in rows) / tokens if tokens else None,
        rows_per100=100 * sum(r["rows"] for r in rows) / tokens if tokens else None,
        io_per_token=sum(r["io"] * r["rounds"] for r in rows) / tokens if tokens else None,
        decode_read_ms=sum(r["read_ms"] * r["cold"] for r in rows) /
                       max(1, sum(r["cold"] for r in rows)),
        doc24_npu_wait_ms=statistics.mean(r["pre_npu_wait"] for r in documents if r["case"] == "doc24"),
        doc24_cpu_ms=statistics.mean(r["pre_cpu"] for r in documents if r["case"] == "doc24"),
        doc24_hc_ms=statistics.mean(r["pre_hc"] for r in documents if r["case"] == "doc24"),
        io_ms=sum(r["io"] * r["rounds"] for r in rows) / rounds,
        tail_per_round=tail / rounds,
        tail_per_token=tail / tokens if tokens else None,
        tail_us_per_wave=1000 * tail / waves if waves else None,
        singles_per_round=sum(r["singles"] for r in rows) / rounds,
        follow_p95_ms=sorted(r["first"] for r in follow)[(95 * len(follow) - 1) // 100],
        chain_ms=statistics.median(r["first"] for r in chain),
        doc_pair_ms=document_pair_ms(rows),
        doc_follow_ms=statistics.median(r["first"] for r in after_doc),
        doc_follow_read_ms=(sum(r["pre_read_ms"] * r["pre_cold"] for r in after_doc) /
                            max(1, sum(r["pre_cold"] for r in after_doc))),
        doc_follow_spec=statistics.mean(r["pre_spec"] for r in after_doc)
                        if all(r.get("pre_spec", "") != "" for r in after_doc) else None,
        chain_new=statistics.mean(r["new"] for r in chain),
        doc_follow_io_ms=statistics.mean(r["pre_io"] for r in after_doc),
        doc_follow_slots=statistics.mean(retained) if len(retained) == len(after_doc) else None,
        doc_follow_cold=statistics.mean(r["pre_cold"] for r in after_doc),
        audit_tps=1000 * sum(r["new"] for r in audit) / sum(r["engine"] for r in audit) if audit else None,
        follow_io_ms=statistics.mean(r["pre_io"] for r in follow),
        chain_io_ms=statistics.mean(r["pre_io"] for r in chain),
        doc24_tps=1000 * sum(r["new"] for r in documents if r["case"] == "doc24") /
                  sum(r["engine"] for r in documents if r["case"] == "doc24"),
        follow_read_ms=sum(r["pre_read_ms"] * r["pre_cold"] for r in follow) /
                       max(1, sum(r["pre_cold"] for r in follow)),
        follow_cpu_ms=statistics.mean(r["pre_cpu"] for r in follow),
        replays=total_if_present("stop_checks"),
        rescues=total_if_present("rescues"),
        doc_tps=1000 * sum(r["new"] for r in documents) / sum(r["engine"] for r in documents),
    )
    for key in ("proj", "moe", "wait"):
        result[key] = sum(r[key] for r in rows) / pairs if pairs else None
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in result.items()}


def validate_probe(batch):
    expected = [f"turn{i}" for i in range(1, 7)] + ["short"]
    if ([r["case"] for r in batch] != expected or any(r["request"] != "LES2" for r in batch)
            or [r["limit"] for r in batch] != [80] * 6 + [16]
            or next((i for i, r in enumerate(batch, 1) if r.get("delay_ms", "") != ""), None)
            not in (2, 5)):
        raise ValueError("Expected one seven-turn scheduling probe")


def probe_summary(batch):
    # Never charge a mixed foreground/background turn entirely to nap.
    full = [r for r in batch[:-1] if r["sched"] and r["nap_bg"] == r["sched"]]
    mixed = [r for r in batch if 0 < r["nap_bg"] < r["sched"]]
    start = next(r for r in batch if r.get("delay_ms", "") != "")
    return dict(allowance_ms=start["delay_ms"], delay_turn=start["turn"],
                sched=sum(r["sched"] for r in batch),
                unknown=sum(r["sched_unknown"] for r in batch),
                nap_bg=sum(r["nap_bg"] for r in batch),
                background=(sum(r["background"] for r in batch)
                            if all(r.get("background", "") != "" for r in batch) else None),
                mixed=[r["turn"] for r in mixed],
                all_nap_samples=[(r["turn"], r["tps"]) for r in full],
                all_background_samples=[(r["turn"], r["tps"]) for r in batch[:-1]
                                        if r["sched"] and r.get("background") == r["sched"]],
                # These are candidates for inspection. A legitimate answer
                # can also terminate before the requested token budget.
                non_budget_ends=[(r["turn"], r["output"], r["end"]) for r in batch[:-1]
                                 if r["end"] not in ("length", "length_utf8")],
                rescues=(sum(r["rescues"] for r in batch[:-1])
                         if all(r.get("rescues", "") != "" for r in batch[:-1]) else None),
                guarded_rounds=(sum(r["guarded_rounds"] for r in batch[:-1])
                                if all(r.get("guarded_rounds", "") != "" for r in batch[:-1]) else None),
                short_correct=batch[-1]["correct"])


def published_runs(path, build, repeat, probe=False, arithmetic=False):
    """Recompute one build from the telemetry-only report CSV."""
    grouped = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["build"] != build:
                continue
            for key, value in row.items():
                if key in {"build", "soc", "case", "mode", "request", "end"} or value == "":
                    continue
                if key == "correct":
                    row[key] = {"True": True, "False": False}[value]
                else:
                    row[key] = json.loads(value)
            grouped.setdefault((row["soc"], row["run"]), []).append(row)
    for batch in grouped.values():
        names = [r["case"] for r in batch]
        expected = [f"turn{i}" for i in range(1, 7)] + ["short"]
        if [r["turn"] for r in batch] != list(range(1, len(batch) + 1)):
            raise ValueError("Missing or repeated turn in CSV")
        if arithmetic:
            validate_arithmetic(batch)
        elif probe:
            validate_probe(batch)
        elif repeat:
            if names != expected * 3 or any(r["request"] != "LES2" for r in batch):
                raise ValueError("Expected an LES2 repeat build")
        else:
            for request in ("Top-8", "LES2"):
                mode = [r["case"] for r in batch if r["request"] == request]
                if not CORE.issubset(mode) or len(mode) != len(set(mode)):
                    raise ValueError("Expected a complete standard build")
        yield batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--csv", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--latest-sustained", action="store_true",
                      help="Require the last two complete passes of the default 80-turn JSONL suite")
    mode.add_argument("--nap-probe", action="store_true", help="Read a seven-turn kirin-nap.jsonl probe")
    mode.add_argument("--arithmetic", action="store_true", help="Read kirin-arithmetic.jsonl")
    mode.add_argument("--repeat-les", action="store_true", help="Read kirin-les-repeat.jsonl")
    parser.add_argument("--build", action="append", help="Select a CSV build. Repeat to pool multiple runs.")
    args = parser.parse_args()
    if args.latest_sustained and args.build:
        parser.error("--latest-sustained reads JSONL, not a build CSV")
    rows, seen, builds = [], set(), set()
    for log in args.logs:
        if args.build:
            batches = itertools.chain.from_iterable(
                published_runs(log, build, args.repeat_les, args.nap_probe, args.arithmetic) for build in args.build)
        else:
            batches = runs(log, args.repeat_les, args.nap_probe, args.latest_sustained, args.arithmetic)
        for batch in batches:
            key = (batch[0]["soc"], batch[0]["run"])
            if key in seen:
                raise ValueError(f"Duplicate run {key}")
            if args.build:
                builds.add(batch[0]["build"])
            if args.nap_probe:
                print(key[0], key[1], json.dumps(probe_summary(batch)))
            rows.extend(batch)
            seen.add(key)
    missing = set(args.build or []) - builds
    if missing:
        parser.error("No rows for build(s) " + ", ".join(sorted(missing)))
    if not rows:
        parser.error("No completed runs")
    devices = [] if args.nap_probe else sorted({r["soc"] for r in rows})
    for soc in devices:
        if args.repeat_les:
            group = [r for r in rows if r["soc"] == soc]
            print(soc, json.dumps(dict(
                turns=len(group),
                reused_early_tails=sum(r.get("reused_early_tail", 0) for r in group),
                short_correct=sum(r["correct"] for r in group if r["case"] == "short"),
                sixth=[(r["limit"], r["output"], r["end"], r["clause_checks"], r["rescues"])
                       for r in group if r["case"] == "turn6"])))
            continue
        for mode in ("Top-8", "LES2", "both"):
            group = [r for r in rows if r["soc"] == soc and mode in ("both", r["request"])]
            score = arithmetic_summary if args.arithmetic else summary
            print(soc, mode, json.dumps(score(group)))
    if args.csv:
        with args.csv.open("x", encoding="utf-8-sig", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
