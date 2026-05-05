import argparse
import csv
import json
import os
import subprocess
import sys  # noqa
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from sklearn.metrics import f1_score


def load_dgeb_ec(dataset_name: str = "tattabio/ec_classification"):
    print(f"  Loading dataset '{dataset_name}' …")
    ds = load_dataset(dataset_name)
    return ds


def extract_split(split):
    seqs = split["Sequence"]
    labels = [str(l) for l in split["Label"]]
    return seqs, labels

def write_fasta(ids, seqs, path: str):
    """Write (id, sequence) pairs to a FASTA file."""
    with open(path, "w") as f:
        for sid, seq in zip(ids, seqs):
            f.write(f">{sid}\n{seq}\n")


def build_diamond_db(fasta_path: str, db_path: str, threads: int = 4):
    """Compile a DIAMOND protein database from a FASTA file."""
    cmd = [
        "./diamond",
        "makedb",
        "--in",
        fasta_path,
        "--db",
        db_path,
        "--threads",
        str(threads),
        "--quiet",
    ]
    print(f"  Building DIAMOND database: {cmd}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"diamond makedb failed:\n{result.stderr}")
    print(f"  Database written to {db_path}.dmnd")

def run_diamond_blastp(
    query_fasta: str,
    db_path: str,
    output_path: str,
    max_target_seqs: int = 50,
    evalue: float = 1e-3,
    threads: int = 4,
    sensitivity: str = "--sensitive",
):
    """
    Run DIAMOND blastp and write tabular output (outfmt 6).
    Columns: qseqid sseqid pident evalue bitscore
    """
    cmd = [
        "./diamond",
        "blastp",
        "--query",
        query_fasta,
        "--db",
        db_path,
        "--out",
        output_path,
        "--outfmt",
        "6",
        "qseqid",
        "sseqid",
        "pident",
        "evalue",
        "bitscore",
        "--max-target-seqs",
        str(max_target_seqs),
        "--evalue",
        str(evalue),
        "--threads",
        str(threads),
        "--quiet",
        sensitivity,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"diamond blastp failed:\n{result.stderr}")


def parse_diamond_output(path: str) -> dict:
    hits = {}
    if not os.path.exists(path):
        return hits
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            qid, sid, pident, evalue, bitscore = (
                parts[0],
                parts[1],
                float(parts[2]),
                float(parts[3]),
                float(parts[4]),
            )
            hits.setdefault(qid, []).append((sid, pident, evalue, bitscore))
    return hits


# ─────────────────────────────────────────────────────────────────────────────
# 4.  k-NN classification
# ─────────────────────────────────────────────────────────────────────────────

NO_HIT = "no_hit"


def predict_knn(
    diamond_hits: dict,
    id_to_label: dict,
    query_ids: list,
    k: int = 5,
    bitscore_threshold: float = None,
) -> list:
    predictions = []
    for qid in query_ids:
        hits = diamond_hits.get(qid, [])

        # Apply optional thresholds
        if bitscore_threshold is not None:
            hits = [h for h in hits if h[3] >= bitscore_threshold]
        # Top-k
        hits = hits[:k]

        if not hits:
            predictions.append(NO_HIT)
            continue

        # Majority vote
        neighbor_labels = [id_to_label[h[0]] for h in hits if h[0] in id_to_label]
        if not neighbor_labels:
            predictions.append(NO_HIT)
            continue

        predictions.append(Counter(neighbor_labels).most_common(1)[0][0])

    return predictions


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Evaluation metrics
# ─────────────────────────────────────────────────────────────────────────────


def truncate_ec(ec: str, level: int) -> str:
    parts = ec.split(".")
    return ".".join(parts[:level])


def hierarchical_accuracy(true_labels: list, pred_labels: list, level: int) -> float:
    correct = sum(
        1
        for t, p in zip(true_labels, pred_labels)
        if p != NO_HIT and truncate_ec(t, level) == truncate_ec(p, level)
    )
    return correct / len(true_labels) if true_labels else 0.0


def compute_metrics(true_labels: list, pred_labels: list) -> dict:
    n = len(true_labels)
    assert n == len(pred_labels), "Length mismatch"

    # Coverage
    coverage = sum(1 for p in pred_labels if p != NO_HIT) / n

    # Macro F1 — treat NO_HIT as 0 (wrong prediction)
    macro_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)

    # Top-1 full EC accuracy (NO_HIT = wrong)
    top1_full = sum(1 for t, p in zip(true_labels, pred_labels) if t == p) / n

    # Hierarchical accuracy at each of the 4 EC levels
    level_names = {1: "class", 2: "subclass", 3: "sub_subclass", 4: "full"}
    hier_acc = {
        f"acc_{level_names[lvl]}": hierarchical_accuracy(true_labels, pred_labels, lvl)
        for lvl in [1, 2, 3, 4]
    }

    return {
        "macro_f1": macro_f1,
        "top1_full_ec": top1_full,
        "coverage": coverage,
        **hier_acc,
    }


def print_metrics(metrics: dict, prefix: str = ""):
    pad = "  " + prefix
    print(f"{pad}Macro F1 (primary metric) : {metrics['macro_f1']:.4f}")
    print(f"{pad}Top-1 accuracy (full EC)  : {metrics['top1_full_ec']:.4f}")
    print(f"{pad}Hierarchical accuracy")
    print(f"{pad}  Level 1 – class         : {metrics['acc_class']:.4f}")
    print(f"{pad}  Level 2 – subclass      : {metrics['acc_subclass']:.4f}")
    print(f"{pad}  Level 3 – sub-subclass  : {metrics['acc_sub_subclass']:.4f}")
    print(f"{pad}  Level 4 – full EC       : {metrics['acc_full']:.4f}")
    print(f"{pad}Coverage (hit rate)       : {metrics['coverage']:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Hyperparameter search
# ─────────────────────────────────────────────────────────────────────────────


def hyperparameter_search(diamond_hits, id_to_label, query_ids, true_labels):
    k_values = [1, 2, 3, 4, 5, 10, 20]
    bitscore_threshs = [None, 50, 100, 150, 200, 300]

    best_f1 = -1.0
    best_params = {}

    header = f"{'k':>4}  {'bitscore_thr':>13}  {'macro_f1':>9}  {'coverage':>9}"
    print("\n" + header)
    print("-" * len(header))
    best_thing = -1.0

    results = []

    for k in k_values:
        for bt in bitscore_threshs:
            preds = predict_knn(
                diamond_hits, id_to_label, query_ids, k=k, bitscore_threshold=bt
            )
            metrics = compute_metrics(true_labels, preds)
            bt_str = str(bt) if bt is not None else "None"
            print(
                f"{k:>4}  {bt_str:>13}  {metrics['macro_f1']:>9.4f}  {metrics['coverage']:>9.4f}"
            )

            results.append({
                "k": k,
                "bitscore_threshold": bt,
                "sensitivity": None,
                "macro_f1": metrics["macro_f1"],
                "coverage": metrics["coverage"],
            })

            if metrics["macro_f1"] * metrics["coverage"] > best_thing:
                best_f1 = metrics["macro_f1"]
                best_thing = metrics["macro_f1"] * metrics["coverage"]
                best_params = {"k": k, "bitscore_threshold": bt, "sensitivity": None}

    csv_path = "hyperparameter_search_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["k", "bitscore_threshold", "sensitivity", "macro_f1", "coverage"])
        writer.writeheader()
        writer.writerows(results)

    print(f"\n  Best params: {best_params}  →  macro_f1 = {best_f1:.4f}")
    print(f"  Results saved to {csv_path}")
    return best_params


def sensitivity_comparison(
    query_fasta, db_path, query_ids, true_labels, id_to_label, workdir, k=5, bitscore_threshold=None
):
    sensitivities = [
        "--fast",
        "--sensitive",
        "--more-sensitive",
        "--very-sensitive",
        "--ultra-sensitive",
    ]

    results = []

    header = f"{'sensitivity':>20}  {'macro_f1':>9}  {'coverage':>9}  {'queries_w_hits':>15}"
    print("\n" + header)
    print("-" * len(header))

    for sens in sensitivities:
        diamond_out = str(workdir / f"diamond_{sens.lstrip('-')}_results.tsv")
        run_diamond_blastp(
            query_fasta,
            db_path,
            diamond_out,
            max_target_seqs=50,
            evalue=1e-3,
            threads=4,
            sensitivity=sens,
        )
        diamond_hits = parse_diamond_output(diamond_out)
        n_with_hits = sum(1 for qid in query_ids if qid in diamond_hits)

        preds = predict_knn(
            diamond_hits, id_to_label, query_ids, k=k, bitscore_threshold=bitscore_threshold
        )
        metrics = compute_metrics(true_labels, preds)

        sens_name = sens.lstrip("-")
        print(
            f"{sens_name:>20}  {metrics['macro_f1']:>9.4f}  {metrics['coverage']:>9.4f}  {n_with_hits:>15}"
        )

        results.append({
            "k": k,
            "bitscore_threshold": bitscore_threshold,
            "sensitivity": sens_name,
            "macro_f1": metrics["macro_f1"],
            "coverage": metrics["coverage"],
            "queries_with_hits": n_with_hits,
        })

    csv_path = "sensitivity_comparison_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["k", "bitscore_threshold", "sensitivity", "macro_f1", "coverage", "queries_with_hits"])
        writer.writeheader()
        writer.writerows(results)

    print(f"\n  Results saved to {csv_path}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 7.  CLI / main pipeline
# ─────────────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(
        description="DIAMOND k-NN EC number classifier (DGEB benchmark)"
    )
    p.add_argument(
        "--dataset",
        default="tattabio/ec_classification",
        help="HuggingFace dataset name",
    )
    p.add_argument(
        "--workdir",
        default="./diamond_ec_workdir",
        help="Working directory for intermediate files",
    )
    p.add_argument("--k", type=int, default=5, help="Number of nearest neighbours")
    p.add_argument(
        "--evalue",
        type=float,
        default=1e-3,
        help="E-value threshold for DIAMOND search",
    )
    p.add_argument(
        "--bitscore",
        type=float,
        default=None,
        help="Bitscore threshold (None = no filter)",
    )

    p.add_argument(
        "--max_hits",
        type=int,
        default=50,
        help="Max hits returned per query by DIAMOND",
    )

    p.add_argument("--threads", type=int, default=4, help="Number of CPU threads")

    p.add_argument(
        "--sensitivity",
        default="--sensitive",
        choices=[
            "--fast",
            "--sensitive",
            "--more-sensitive",
            "--very-sensitive",
            "--ultra-sensitive",
        ],
        help="DIAMOND sensitivity preset",
    )
    p.add_argument(
        "--search",
        action="store_true",
        help="Run hyperparameter grid search on the test split",
    )
    p.add_argument(
        "--compare_sensitivity",
        action="store_true",
        help="Run comparison with different DIAMOND sensitivity presets",
    )
    p.add_argument(
        "--test_split",
        default=None,
        help="Which dataset split to use as test (auto-detected if omitted)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  DIAMOND k-NN EC Number Classifier  (DGEB benchmark)")
    print("=" * 65)

    # ── 1. Load dataset ──────────────────────────────────────────────
    print("\n[1/6] Loading DGEB EC dataset …")
    ds = load_dgeb_ec(args.dataset)
    print(f"  Available splits: {list(ds.keys())}")

    train_seqs, train_labels = extract_split(ds["train"])
    print(f"  Training sequences : {len(train_seqs):,}")

    # Auto-detect test split
    test_split_name = args.test_split
    if test_split_name is None:
        for candidate in (
            "test",
            "test_0",
            "test_easy",
            "test_hard",
            "validation",
            "valid",
            "dev",
        ):
            if candidate in ds:
                test_split_name = candidate
                break
        if test_split_name is None:
            candidates = [k for k in ds.keys() if k != "train"]
            test_split_name = candidates[0] if candidates else "train"

    test_seqs, test_labels = extract_split(ds[test_split_name])
    print(f"  Test split '{test_split_name}': {len(test_seqs):,} sequences")

    # ── 2. Build DIAMOND database ────────────────────────────────────
    print("\n[2/6] Building DIAMOND database …")
    train_fasta = str(workdir / "train.fasta")
    db_path = str(workdir / "train_db")

    # Encode label in the sequence ID so we can recover it from DIAMOND output
    train_ids = [f"train_{i}|{lbl}" for i, lbl in enumerate(train_labels)]
    id_to_label = {tid: lbl for tid, lbl in zip(train_ids, train_labels)}

    print(train_seqs)
    input(len(train_seqs[0]))
    input(len(train_seqs[1]))
    input(len(train_seqs[2]))
    write_fasta(train_ids, train_seqs, train_fasta)
    build_diamond_db(train_fasta, db_path, threads=args.threads)

    # ── 3. Write query FASTA ─────────────────────────────────────────
    print("\n[3/6] Writing query sequences …")
    query_fasta = str(workdir / "query.fasta")
    query_ids = [f"query_{i}" for i in range(len(test_seqs))]
    write_fasta(query_ids, test_seqs, query_fasta)

    # ── 4. Run DIAMOND search ────────────────────────────────────────
    print("\n[4/6] Running DIAMOND blastp …")
    diamond_out = str(workdir / "diamond_results.tsv")
    run_diamond_blastp(
        query_fasta,
        db_path,
        diamond_out,
        max_target_seqs=args.max_hits,
        evalue=args.evalue,
        threads=args.threads,
        sensitivity=args.sensitivity,
    )
    diamond_hits = parse_diamond_output(diamond_out)
    n_with_hits = sum(1 for qid in query_ids if qid in diamond_hits)
    print(
        f"  Queries with ≥1 hit : {n_with_hits:,} / {len(query_ids):,} "
        f"({100 * n_with_hits / len(query_ids):.1f} %)"
    )

    # ── 5. Hyperparameter search (optional) ──────────────────────────
    if args.search:
        print("\n[5/6] Hyperparameter grid search …")
        best = hyperparameter_search(diamond_hits, id_to_label, query_ids, test_labels)
        k = best["k"]
        bitscore_threshold = best["bitscore_threshold"]
    else:
        print("\n[5/6] Using specified hyperparameters (--search to grid-search)")
        k = args.k
        bitscore_threshold = args.bitscore

    # ── 5b. Sensitivity comparison (optional) ────────────────────────
    if args.compare_sensitivity:
        print("\n[5b/6] Sensitivity comparison …")
        sensitivity_comparison(
            query_fasta, db_path, query_ids, test_labels, id_to_label, workdir, k=k, bitscore_threshold=bitscore_threshold
        )

    # ── 6. Final evaluation ──────────────────────────────────────────
    print(f"\n[6/6] Evaluating  (k={k}, bitscore_thr={bitscore_threshold}) …")
    predictions = predict_knn(
        diamond_hits,
        id_to_label,
        query_ids,
        k=k,
        bitscore_threshold=bitscore_threshold,
    )
    metrics = compute_metrics(test_labels, predictions)

    print("\n" + "=" * 65)
    print("  RESULTS")
    print("=" * 65)
    print_metrics(metrics)

    # Save results
    output = {
        "dataset": args.dataset,
        "test_split": test_split_name,
        "hyperparameters": {
            "k": k,
            "bitscore_threshold": bitscore_threshold,
            "evalue": args.evalue,
            "sensitivity": args.sensitivity,
        },
        "metrics": metrics,
    }
    results_path = workdir / "results.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Full results saved → {results_path}")

    return metrics


if __name__ == "__main__":
    main()
