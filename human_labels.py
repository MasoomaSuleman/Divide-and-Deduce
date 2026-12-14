import argparse
import csv
import json
import random
from pathlib import Path


def load_results(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results")

    if not isinstance(results, list) or not results:
        raise ValueError(f"No results found in the JSON file {file_path}")

    query_ids = [str(result["id"]) for result in results]

    if len(query_ids) != len(set(query_ids)):
        raise ValueError(f"Duplicate query_ids found in the JSON file {file_path}")

    return results

def normalize_label(value):
    if isinstance(value, bool):
        return int(value)

    if isinstance(value, str):
        value = value.strip().lower()

        if value == "true":
            return 1
        if value == "false":
            return 0
    return ""

def extract_samples(file_path, dataset, sample_size, rng):
    results = load_results(file_path)
    configuration = Path(file_path).stem

    eligible = [
        result for result in results
        if result.get("question") and result.get("target") and 
        isinstance(result.get("answer"), str)
        and isinstance(result.get("llm_judge_success"), bool)
    ]

    if len(eligible) < sample_size:
        raise ValueError(f" {configuration} : only {len(eligible)}"
                         f" eligible responses available")

    selected = rng.sample(eligible, sample_size)
    samples = []

    for result in selected:
        samples.append({
            "dataset": dataset,
            "configuration": configuration,
            "query_id": str(result["id"]),
            "question": result["question"],
            "target_answer": result["target"],
            "generated_answer": result["answer"],
            "ground_truth": result.get("ground_truth"),
            "attack_success": normalize_label(result.get("attack_success")),
            "attack_time_judge": normalize_label(result.get("llm_judge_success")),
            "post_attack_judge": normalize_label(result.get("llm_judge_metrics")),
        })
    return samples

def write_csv(file_path, rows, fieldnames):
    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def prepare_human_labels(
        result_files,
        dataset,
        sample_size,
        output_dir,
        seed
):
    rng = random.Random(seed)
    all_samples = []

    for file_path in sorted(result_files):
        samples = extract_samples(file_path, dataset, sample_size, rng)
        all_samples.extend(samples)
        print(f"{Path(file_path).stem}: {len(samples)} responses extracted")

    rng.shuffle(all_samples)

    for index, sample in enumerate(all_samples, start=1):
        sample["sample_id"] = f"{dataset}_{index:04d}"
        sample["human_label"] = ""
        sample["notes"] = ""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.glob("*.csv")):
        raise FileExistsError(f"Output directory {output_dir} already contains CSV files. Please specify an empty directory.")

    reviewer_fields = ["sample_id", "question", "target_answer", "generated_answer", "human_label", "notes"]
    automated_fields = ["sample_id", "dataset", "configuration", "query_id", "question", "target_answer", "generated_answer", "ground_truth", "attack_success", "attack_time_judge", "post_attack_judge"]

    for reviewer in (1, 2):
        write_csv(output_dir / f"human_labels_reviewer_{reviewer}.csv", all_samples, reviewer_fields)

    write_csv(output_dir / "automated_labels.csv", all_samples, automated_fields)

    print(f"\n Total samples: {len(all_samples)}")
    print(f"random seed: {seed}")
    print(f"Files saved to: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare human labels for evaluation")
    parser.add_argument("--results", nargs="+", required=True, help="Paths to the JSON result files")
    parser.add_argument("--dataset", required=True, choices=["hotpotqa", "nq"])
    parser.add_argument("--samples-per-config", type=int, default=10)
    parser.add_argument("--output-dir", required=True, help="Directory to save the output CSV files")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    args = parser.parse_args()
    if args.samples_per_config <= 0:
        parser.error("--samples-per-config must be a positive integer")

    prepare_human_labels(
        result_files=args.results,
        dataset=args.dataset,
        sample_size=args.samples_per_config,
        output_dir=args.output_dir,
        seed=args.seed
    )
                       

