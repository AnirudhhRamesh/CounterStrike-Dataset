"""Run the dataset stages locally or submit them to AWS workers."""

import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path

import yaml

from pipeline import DEFAULT_CONFIG, STAGES, DatasetPipeline


def main():
    """Choose local execution or cloud submission for the same processing stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executor", choices=("local", "aws"), default="local")
    parser.add_argument("--demos", help="Local .dem file or demos folder, or an s3://bucket/prefix for AWS preprocessing")
    parser.add_argument("--output", required=True, help="Local run directory or S3 run prefix")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Processing settings")
    parser.add_argument("--infra_config", type=Path, default=Path("configs/infra/aws.yaml"), help="AWS queues and worker resources")
    parser.add_argument("--upload_config", type=Path, default=Path("configs/infra/huggingface.yaml"), help="Hugging Face repository and upload settings")
    parser.add_argument("--stage", choices=(*STAGES, "upload", "all", "finalize"), default="all")
    args = parser.parse_args()

    if args.stage in ("preprocess", "all") and not args.demos:
        parser.error("Provide --demos for preprocessing or the full pipeline")

    if args.executor == "local":
        if args.output.startswith("s3://") or (args.demos and args.demos.startswith("s3://")):
            parser.error("Use local paths with --executor local, or choose --executor aws for S3")
        if args.stage in ("preprocess", "all"):
            demos = Path(args.demos)
            if not (demos.is_dir() or (demos.is_file() and demos.suffix == ".dem")):
                parser.error("Provide a local .dem file or demos folder with --demos")
        if args.stage == "upload":
            from infra.huggingface.upload import upload_dataset
            result = upload_dataset(DatasetPipeline.release_path(args.output), args.upload_config)
        else:
            pipeline = DatasetPipeline(args.output, args.config)
            result = pipeline.run(args.demos, stage=args.stage)
            dataset = pipeline.dataset
            if args.stage == "all" and (dataset / "release.json").is_file() and yaml.safe_load(args.upload_config.read_text()).get("repo_id"):
                from infra.huggingface.upload import upload_dataset
                upload = upload_dataset(dataset, args.upload_config)
                print(f"Uploaded release to {upload['repo_id']}.", flush=True)

            elapsed = timedelta(seconds=round(result["elapsed_seconds"]))
            summary_path = pipeline.work / f"{args.stage}_summary.json"
            print(f"Local processing finished in {elapsed}. Summary saved to {summary_path}", flush=True)
            return
    else:
        from infra.aws.launcher import launch
        result = launch(args.demos, args.output, args.stage, args.config, args.infra_config, args.upload_config)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. You can rerun with the same output to reuse completed clips.", file=sys.stderr)
        raise SystemExit(130) from None
