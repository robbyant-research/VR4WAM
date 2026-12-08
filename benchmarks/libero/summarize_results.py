# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import os
import json
import argparse
from collections import defaultdict
import pandas as pd
import math

try:  # run as a script (the manager / runner): this directory is sys.path[0]
    import libero_pro
    import libero_plus_instructions
except ImportError:  # imported as benchmarks.libero.summarize_results
    from benchmarks.libero import libero_pro
    from benchmarks.libero import libero_plus_instructions

def format_time(seconds):
    """Format seconds as a human-readable duration string.

    - Below 1 minute: SS
    - Below 1 hour: MMSS
    - 1 hour or longer: HHMMSS
    """
    seconds = round(seconds)  # Round to integer seconds

    if seconds < 60:
        return f"{seconds:02d}s"
    elif seconds < 3600:
        minutes = seconds // 60
        remaining_seconds = seconds % 60
        return f"{minutes:02d}m{remaining_seconds:02d}s"
    else:
        hours = seconds // 3600
        remaining = seconds % 3600
        minutes = remaining // 60
        remaining_seconds = remaining % 60
        return f"{hours:02d}h{minutes:02d}m{remaining_seconds:02d}s"

def summarize_results(output_dir):
    """Summarize all evaluation results.

    Args:
        output_dir: Root directory containing result files.
    """
    # Store statistics for each suite
    suite_stats = defaultdict(lambda: {
        'total_tasks': 0,
        'total_trials': 0,
        'total_successes': 0,
        'total_time': 0,
        'max_time': 0,
        'psnr_sum': 0.0,
        'psnr_count': 0
    })

    # Store detailed per-task results
    task_results = {}
    has_psnr_metric = False
    instruction_modes = set()  # LIBERO-Plus instruction protocol of each result

    # Iterate over all suite directories
    for suite in ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90", *libero_pro.ALL_SUITES]:
        suite_dir = os.path.join(output_dir, suite)
        if not os.path.exists(suite_dir):
            continue

        # Read all result files
        for filename in os.listdir(suite_dir):
            if not filename.startswith('gpu') or not filename.endswith('_results.json'):
                continue

            with open(os.path.join(suite_dir, filename), 'r') as f:
                result = json.load(f)

            # Extract task ID from the filename
            parts = filename.split('_')
            task_id = int(parts[1].replace('task', ''))

            # Create the task identifier (suite_taskid)
            task_key = f"{suite}_{task_id}"

            stats = suite_stats[suite]
            stats['total_tasks'] += 1
            stats['total_trials'] += result['total_episodes']
            stats['total_successes'] += result['successes']
            stats['total_time'] += result['duration']
            stats['max_time'] = max(stats['max_time'], result['duration'])
            if 'future_video_psnr_mean' in result:
                has_psnr_metric = True
                if result['future_video_psnr_mean'] is not None:
                    stats['psnr_sum'] += float(result['future_video_psnr_mean'])
                    stats['psnr_count'] += 1

            # Store detailed task results
            task_result = {
                'success_rate': result['successes'] / result['total_episodes'] * 100,
                'duration': result['duration'],
                'total_episodes': result['total_episodes'],
                'successes': result['successes'],
                'task_description': result['task_description'] if 'task_description' in result else ''
            }
            if 'instruction_source' in result:  # LIBERO-PRO results only
                task_result['instruction_source'] = result['instruction_source']
            instruction_modes.add(libero_plus_instructions.result_mode(result))
            if 'instruction_mode' in result:  # corrected LIBERO-Plus instructions only
                for key in ('instruction_mode', 'instruction_kind', 'released_task_description'):
                    task_result[key] = result.get(key)
            if 'future_video_psnr_mean' in result:
                task_result['future_video_psnr_mean'] = (
                    float(result['future_video_psnr_mean'])
                    if result['future_video_psnr_mean'] is not None
                    else None
                )
            task_results[task_key] = task_result

    if len(instruction_modes) > 1:
        raise ValueError(f"Mixed LIBERO-Plus instruction protocols {sorted(instruction_modes)} under {output_dir}; "
                         "results of the two protocols are never summarized together.")
    instruction_mode = next(iter(instruction_modes), libero_plus_instructions.DEFAULT_MODE)

    # Print summary results
    print("\n=== Evaluation Results Summary ===")
    print("\nStatistics for each task suite:")

    total_success_rate = 0
    total_time = 0
    total_suites = 0
    overall_psnr_sum = 0.0
    overall_psnr_count = 0

    # Prepare DataFrame rows
    df_data = {
        'Task Suite': [],
        'Success Rate (%)': [],
        'Average Time (s)': [],
        'Max Time (s)': []
    }
    if has_psnr_metric:
        df_data['Average Future PSNR (dB)'] = []

    for suite, stats in suite_stats.items():
        if stats['total_trials'] > 0:
            success_rate = stats['total_successes'] / stats['total_trials'] * 100
            avg_time = stats['total_time'] / stats['total_tasks']
            max_time = stats['max_time']
            suite_avg_psnr = None
            if has_psnr_metric:
                suite_avg_psnr = (
                    stats['psnr_sum'] / stats['psnr_count']
                    if stats['psnr_count'] > 0
                    else None
                )

            print(f"\n{suite}:")
            print(f"- Tasks completed: {stats['total_tasks']}")
            print(f"- Total attempts: {stats['total_trials']}")
            print(f"- Successful attempts: {stats['total_successes']}")
            print(f"- Success rate: {success_rate:.2f}%")
            print(f"- Total time: {format_time(stats['total_time'])}")
            print(f"- Average time per task: {format_time(avg_time)}")
            print(f"- Longest task time: {format_time(max_time)}")
            if has_psnr_metric:
                if suite_avg_psnr is not None:
                    print(f"- Average future-video PSNR: {suite_avg_psnr:.4f} dB")
                else:
                    print("- Average future-video PSNR: N/A")

            # Append to DataFrame rows
            df_data['Task Suite'].append(suite)
            df_data['Success Rate (%)'].append(f"{success_rate:.2f}")
            df_data['Average Time (s)'].append(f"{avg_time:.2f}")
            df_data['Max Time (s)'].append(f"{max_time:.2f}")
            if has_psnr_metric:
                df_data['Average Future PSNR (dB)'].append(
                    f"{suite_avg_psnr:.4f}" if suite_avg_psnr is not None else "N/A"
                )

            total_success_rate += success_rate
            total_time += stats['total_time']
            total_suites += 1
            if has_psnr_metric:
                overall_psnr_sum += stats['psnr_sum']
                overall_psnr_count += stats['psnr_count']

    if total_suites > 0:
        print("\nOverall statistics:")
        avg_success_rate = total_success_rate/total_suites
        avg_task_time = total_time/sum(s['total_tasks'] for s in suite_stats.values())
        max_task_time = max(s['max_time'] for s in suite_stats.values())
        overall_avg_psnr = None
        if has_psnr_metric:
            overall_avg_psnr = overall_psnr_sum / overall_psnr_count if overall_psnr_count > 0 else None

        print(f"- Average success rate: {avg_success_rate:.2f}%")
        print(f"- Total time: {format_time(total_time)}")
        print(f"- Average time per task: {format_time(avg_task_time)}")
        print(f"- Longest task time: {format_time(max_task_time)}")
        if has_psnr_metric:
            if overall_avg_psnr is not None:
                print(f"- Average future-video PSNR: {overall_avg_psnr:.4f} dB")
            else:
                print("- Average future-video PSNR: N/A")

        # Add an overall summary row
        df_data['Task Suite'].append('Overall')
        df_data['Success Rate (%)'].append(f"{avg_success_rate:.2f}")
        df_data['Average Time (s)'].append(f"{avg_task_time:.2f}")
        df_data['Max Time (s)'].append(f"{max_task_time:.2f}")
        if has_psnr_metric:
            df_data['Average Future PSNR (dB)'].append(
                f"{overall_avg_psnr:.4f}" if overall_avg_psnr is not None else "N/A"
            )

    # Create and save the DataFrame
    df = pd.DataFrame(df_data)

    # Use the last checkpoint path component as the title
    ckpt_path = os.environ.get('CKPT', '')
    title = os.path.basename(ckpt_path) if ckpt_path else 'Results'

    # Transpose the DataFrame and use Task Suite as column names
    df = df.set_index('Task Suite').T

    # Add a title line to the CSV file
    with open(os.path.join(output_dir, 'summary.csv'), 'w') as f:
        f.write(f"{title}\n")  # Write the title
        df.to_csv(f)

    # Create the per-task success-rate CSV
    task_success_data = {
        'Task': [],
        'Description': [],
        'Success Rate (%)': []
    }
    if has_psnr_metric:
        task_success_data['Future Video PSNR (dB)'] = []

    # Group tasks by suite
    suite_tasks = defaultdict(list)
    for task in task_results:
        suite = task.rsplit('_', 1)[0]  # same as the first two tokens for the standard suites
        suite_tasks[suite].append(task)

    # Sort tasks within each suite
    for suite in suite_tasks:
        suite_tasks[suite].sort(key=lambda x: int(x.split('_')[-1]))

    # Fill per-task success-rate rows
    for suite in sorted(suite_tasks.keys()):
        for task in suite_tasks[suite]:
            result = task_results[task]
            task_success_data['Task'].append(task)
            task_success_data['Description'].append(
                result['task_description'] if 'task_description' in result else ''
            )
            task_success_data['Success Rate (%)'].append(f"{result['success_rate']:.2f}")
            if has_psnr_metric:
                psnr = result['future_video_psnr_mean'] if 'future_video_psnr_mean' in result else None
                task_success_data['Future Video PSNR (dB)'].append(
                    f"{psnr:.4f}" if psnr is not None else "N/A"
                )

    suite_stats_output = {}
    for suite, stats in suite_stats.items():
        suite_stats_output[suite] = {
            'total_tasks': stats['total_tasks'],
            'total_trials': stats['total_trials'],
            'total_successes': stats['total_successes'],
            'total_time': stats['total_time'],
            'max_time': stats['max_time'],
        }
        if has_psnr_metric:
            suite_stats_output[suite]['average_future_video_psnr'] = (
                stats['psnr_sum'] / stats['psnr_count'] if stats['psnr_count'] > 0 else None
            )

    # Create and save the task success-rate DataFrame
    task_success_df = pd.DataFrame(task_success_data)
    task_success_df.to_csv(os.path.join(output_dir, 'task_success_rates.csv'), index=False)

    # Save the detailed JSON summary
    summary_file = os.path.join(output_dir, 'summary.json')
    overall_stats = {
        'average_success_rate': total_success_rate/total_suites if total_suites > 0 else 0,
        'total_time': total_time,
        'average_task_time': total_time/sum(s['total_tasks'] for s in suite_stats.values()) if suite_stats else 0,
    }
    if has_psnr_metric:
        overall_stats['average_future_video_psnr'] = (
            overall_psnr_sum / overall_psnr_count if overall_psnr_count > 0 else None
        )

    summary_doc = {
        'run_id': os.path.basename(output_dir),
        'ckpt': os.environ.get('CKPT', ''), # Checkpoint path
        'config': os.environ.get('CONFIG', ''), # Config path
        'suite_stats': suite_stats_output,
        'task_results': task_results,
        'overall': overall_stats
    }
    if instruction_mode != libero_plus_instructions.DEFAULT_MODE:  # corrected LIBERO-Plus instructions only
        summary_doc['instruction_mode'] = instruction_mode
    with open(summary_file, 'w') as f:
        json.dump(summary_doc, f, indent=4)

    print(f"\n=== Run Information ===")
    print(f"Run ID: {os.path.basename(output_dir)}")
    print(f"Results directory: {output_dir}")
    print(f"Summary file: {summary_file}")
    print(f"Summary CSV: {os.path.join(output_dir, 'summary.csv')}")
    print(f"Task success rates CSV: {os.path.join(output_dir, 'task_success_rates.csv')}")

    # Print the task success-rate table
    print("\n=== Task Success Rates ===")
    print(task_success_df.to_string(index=False))

    # Print the transposed summary table
    print("\n=== Results Table ===")
    print(df.to_string(index=False))

    return task_results


def _find_task_classification():
    """Locate LIBERO-Plus's task_classification.json inside the installed libero package."""
    try:
        import libero.libero
        path = os.path.join(
            os.path.dirname(libero.libero.__file__), "benchmark", "task_classification.json"
        )
        return path if os.path.exists(path) else None
    except Exception:
        return None


def libero_plus_breakdown(task_results, tc_path, output_dir):
    """LIBERO-Plus per-perturbation-category (x difficulty) success breakdown.

    Joins each evaluated ``<suite>_<task_id>`` to its category + difficulty_level via
    task_classification.json (its ``id`` is 1-based = task_id + 1 at task_order_index 0),
    then aggregates the success rate per category (the leaderboard's 7 dimensions) and per
    category x difficulty.
    """
    # Render backend that produced these numbers — osmesa px != egl px, so a number is only comparable
    # WITHIN one backend. Stamp it into the json so a comparison can refuse a mix.
    backend = None
    _bf = os.path.join(output_dir, "_backend.txt")
    if os.path.exists(_bf):
        backend = open(_bf).read().strip()
    backend = backend or os.environ.get("MUJOCO_GL")

    with open(tc_path) as f:
        tc = json.load(f)
    lut = {}
    for suite, recs in tc.items():
        for r in recs:
            lut[(suite, int(r["id"]))] = (r.get("category", "?"), r.get("difficulty_level"))

    cat = defaultdict(lambda: {"succ": 0, "trials": 0, "tasks": 0})
    cat_lvl = defaultdict(lambda: {"succ": 0, "trials": 0, "tasks": 0})
    unmatched = 0
    for task_key, res in task_results.items():
        suite, task_id = task_key.rsplit("_", 1)
        rec = lut.get((suite, int(task_id) + 1))
        if rec is None:
            unmatched += 1
            continue
        category, level = rec
        for bucket in (cat[category], cat_lvl[(category, level)]):
            bucket["succ"] += res["successes"]
            bucket["trials"] += res["total_episodes"]
            bucket["tasks"] += 1

    print("\n=== LIBERO-Plus per-category success (7-dim OOD breakdown) ===")
    rows = []
    for category in sorted(cat, key=lambda c: -cat[c]["trials"]):
        s = cat[category]
        sr = s["succ"] / s["trials"] * 100 if s["trials"] else 0.0
        print(f"  {category:24s}: {sr:6.2f}%  ({s['succ']}/{s['trials']}, {s['tasks']} tasks)")
        rows.append({"category": category, "success_rate": round(sr, 2),
                     "successes": s["succ"], "trials": s["trials"], "tasks": s["tasks"]})
    tot_s = sum(s["succ"] for s in cat.values())
    tot_t = sum(s["trials"] for s in cat.values())
    tot_sr = tot_s / tot_t * 100 if tot_t else 0.0
    print(f"  {'TOTAL':24s}: {tot_sr:6.2f}%  ({tot_s}/{tot_t})")
    if unmatched:
        print(f"  ({unmatched} evaluated tasks not found in task_classification.json)")

    lvl_rows = [
        {"category": c, "difficulty": lv, "success_rate": round(
            s["succ"] / s["trials"] * 100 if s["trials"] else 0.0, 2),
         "successes": s["succ"], "trials": s["trials"], "tasks": s["tasks"]}
        for (c, lv), s in sorted(cat_lvl.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))
    ]
    modes = {res.get("instruction_mode") or libero_plus_instructions.DEFAULT_MODE for res in task_results.values()}
    if len(modes) > 1:
        raise ValueError(f"Mixed LIBERO-Plus instruction protocols {sorted(modes)}; never broken down together.")
    instruction_mode = next(iter(modes), libero_plus_instructions.DEFAULT_MODE)
    print(f"  instruction protocol: {instruction_mode}")
    with open(os.path.join(output_dir, "libero_plus_categories.json"), "w") as f:
        json.dump({"backend": backend, "instruction_mode": instruction_mode, "per_category": rows,
                   "per_category_difficulty": lvl_rows,
                   "total": {"success_rate": round(tot_sr, 2), "successes": tot_s, "trials": tot_t},
                   "unmatched": unmatched}, f, indent=2)
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, "libero_plus_categories.csv"), index=False)
    print("  saved: libero_plus_categories.csv / .json")


def libero_pro_breakdown(task_results, output_dir):
    """LIBERO-PRO success per perturbation and per perturbation x base suite.

    Every evaluated ``<base>_<perturbation>_<task_id>`` is grouped by perturbation (Object, Position,
    Semantic, Task, Environment; pooled over the four base suites) and by perturbation x base suite.
    Pooling episodes equals the mean over suites when every suite has 10 tasks x 50 trials. The
    unperturbed "Original" column comes from the vanilla bench of the same checkpoint.
    """
    backend = None
    _bf = os.path.join(output_dir, "_backend.txt")
    if os.path.exists(_bf):
        backend = open(_bf).read().strip()
    backend = backend or os.environ.get("MUJOCO_GL")

    per_pert = defaultdict(lambda: {"succ": 0, "trials": 0, "tasks": 0})
    cells = defaultdict(lambda: {"succ": 0, "trials": 0, "tasks": 0})
    sources = defaultdict(set)
    for task_key, res in task_results.items():
        parts = libero_pro.split_suite(task_key.rsplit("_", 1)[0])
        if parts is None:
            continue
        base, pert = parts
        for bucket in (per_pert[pert], cells[(pert, base)]):
            bucket["succ"] += res["successes"]
            bucket["trials"] += res["total_episodes"]
            bucket["tasks"] += 1
        sources[pert].add(res.get("instruction_source", "unrecorded"))

    def _rate(s):
        return round(s["succ"] / s["trials"] * 100, 2) if s["trials"] else 0.0

    rows, cell_rows = [], []
    for pert in libero_pro.PERTURBATIONS:
        if pert not in per_pert:
            continue
        s = per_pert[pert]
        rows.append({"perturbation": pert, "label": libero_pro.LABELS[pert], "success_rate": _rate(s),
                     "successes": s["succ"], "trials": s["trials"], "tasks": s["tasks"],
                     "suites": sum(1 for (p, _b) in cells if p == pert),
                     "instruction_source": ",".join(sorted(sources[pert]))})
        for base in libero_pro.BASE_SUITES:
            if (pert, base) in cells:
                c = cells[(pert, base)]
                cell_rows.append({"perturbation": pert, "label": libero_pro.LABELS[pert], "suite": base,
                                  "success_rate": _rate(c), "successes": c["succ"],
                                  "trials": c["trials"], "tasks": c["tasks"]})
    tot = {"succ": sum(s["succ"] for s in per_pert.values()),
           "trials": sum(s["trials"] for s in per_pert.values())}

    print("\n=== LIBERO-PRO success per perturbation x base suite (%) ===")
    header = f"  {'perturbation':22s}" + "".join(f"{b:>16s}" for b in libero_pro.BASE_SUITES) + f"{'pooled':>10s}"
    print(header)
    for row in rows:
        line = f"  {row['label'] + ' (' + row['perturbation'] + ')':22s}"
        for base in libero_pro.BASE_SUITES:
            c = cells.get((row["perturbation"], base))
            line += f"{_rate(c):>16.2f}" if c else f"{'-':>16s}"
        print(line + f"{row['success_rate']:>10.2f}   ({row['successes']}/{row['trials']}, "
                     f"instruction={row['instruction_source']})")
    print(f"  {'TOTAL':22s}{'':64s}{_rate(tot):>10.2f}   ({tot['succ']}/{tot['trials']})")

    with open(os.path.join(output_dir, "libero_pro_breakdown.json"), "w") as f:
        json.dump({"benchmark": "libero_pro", "backend": backend, "per_perturbation": rows,
                   "per_perturbation_suite": cell_rows,
                   "total": {"success_rate": _rate(tot), "successes": tot["succ"], "trials": tot["trials"]}},
                  f, indent=2)
    pd.DataFrame(cell_rows).to_csv(os.path.join(output_dir, "libero_pro_breakdown.csv"), index=False)
    print("  saved: libero_pro_breakdown.csv / .json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, required=True,
                      help='Root directory containing evaluation results')
    parser.add_argument('--task_classification', type=str, default=None,
                      help='LIBERO-Plus task_classification.json; if given or auto-found in the '
                           'installed libero package, adds the per-category x difficulty OOD breakdown.')
    args = parser.parse_args()

    task_results = summarize_results(args.output_dir)

    is_pro = any(libero_pro.split_suite(key.rsplit("_", 1)[0]) for key in task_results)
    tc = args.task_classification or _find_task_classification()
    if tc and os.path.exists(tc) and not is_pro:
        libero_plus_breakdown(task_results, tc, args.output_dir)
    if is_pro:
        libero_pro_breakdown(task_results, args.output_dir)

if __name__ == '__main__':
    main()
